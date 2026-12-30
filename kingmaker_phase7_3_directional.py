"""Independent Phase 7.3. Concept reference TradeWiseWithEase BE-ABRM. No Pine source incorporated."""
import sys,shutil,json,math,zipfile,pickle,collections,itertools
from pathlib import Path
from types import SimpleNamespace as NS
from functools import lru_cache
from copy import copy
old=Path('data/pivot72_20261229_182502')
out=Path(sys.argv[1]);stage=sys.argv[2];out.mkdir(exist_ok=True)
if not (out/'input.tmp').exists():shutil.copyfile(old/'input.tmp',out/'input.tmp')
sys.argv[2]='prep'
import kingmaker_phase7_2_pivot as p
from kingmaker_phase7_2_pivot import b,u,x,k,a,r,M,np,pd,days,save,read,write
def hashes():return {f:h for f,h in p.hashes().items() if f!=Path(__file__).name}
if not (out/'hashes_before.json').exists():write('hashes_before.json',json.dumps(hashes()))
bench={'D0':('T10','V1'),'Open':('T10','legacy12'),'Recheck':('T10','V14'),'Buffer':('P6-R','E8_30_12')}
def baseline():
 p.pivots();recs=[];prior=pd.read_csv(old/'complete_daily_pnl.csv');single=pd.read_csv('data/phase72_no_reentry.csv')
 q=pd.read_csv(old/'complete_trade_ledger.csv')
 for cap in [1,2]:
  for lab,(n,key) in bench.items():
   c=p.cfg[key];t,bad,_=p.replay(n,c if cap==2 else c[:-1]+(-1,))
   z,y,_=b.metrics(t,t,bad)
   assert np.allclose(y,(single if cap==1 else prior)[n+' '+key])
   tr=q[(q.strategy==n)&(q.rule==key)]
   if cap==1:tr=tr[tr.number==1]
   assert len(tr)==len(t) and all(str(h[f])==str(j[f]) for h,j in zip(t,tr.to_dict('records')) for f in ['entry','exit','key','buy','sell','net'])
   recs.append(dict(cap=cap,rule=lab,**z))
   print(lab,cap,len(t),z['net'],z['dd'])
 save('baseline_reconciliation',recs)
def spot(idx,d):return x.spot['C',d,idx]
def market():
 rows=[];windows=[]
 for idx in u.INDICES:
  for d in days:
   O,H,L,C,_=spot(idx,d);c=np.r_[O[0],C];diff=np.diff(c)
   start=pd.Timestamp(d+' 09:15');ts=lambda j:start+j*M
   up=c/np.minimum.accumulate(c)-1;dn=1-c/np.maximum.accumulate(c)
   sign=1 if max(up)>=max(dn) else -1
   j=int(np.argmax(up if sign==1 else dn));i=int(np.argmin(sign*c[:j+1]))
   path=c[i:j+1]*sign;move=100*max(max(up),max(dn));eff=(path[-1]-path[0])/max(.001,abs(np.diff(path)).sum())
   f=r.frames[idx,d,5];atr=f.atr.iloc[0]
   rolling=pd.Series(C).diff(15).abs()/pd.Series(abs(diff)).rolling(15).sum()
   prev=prior[idx,d];gap=100*(O[0]/prev.c-1);ret=100*(C[-1]/O[0]-1)
   strong=move>=.75 and eff>=.20
   slow=move>=.5 and j-i>=90 and eff>=.12
   opening=sign*(c[30]-c[0])>.002*c[0] and i<30
   pull=max(np.maximum.accumulate(path)-path)
   flags={'strong '+('bull' if sign>0 else 'bear'):strong,'slow '+('bull' if sign>0 else 'bear'):slow,'opening':opening,'gap up':gap>.25 and sign>0 and ret>0,'gap down':gap<-.25 and sign<0 and ret<0,'morning reversal':15<=i<165 and sign*(c[i]-c[0])<-.002*c[0],'afternoon reversal':i>=165 and sign*(c[i]-c[0])<-.002*c[0],'pullback':pull>.5*atr and move>=.5,'compression expansion':np.ptp(c[:61])<2*atr and np.ptp(c[61:])>4*atr,'range':move<.5,'choppy':True}
   rec=dict(day=d,month=d[:7],index=idx,open=O[0],close=C[-1],high=max(H),low=min(L),range_points=max(H)-min(L),gap=gap,ret=ret,up=100*max(up),down=100*max(dn),direction=sign,move=move,atr_move=(path[-1]-path[0])/atr,eff=eff,session_eff=abs(c[-1]-c[0])/sum(abs(diff)),pullback=pull,turns=sum(diff[1:]*diff[:-1]<0),trending=sum(rolling>=.35),consolidating=sum(rolling<.35),begin=ts(i),end=ts(j),duration=j-i,regime=next(t for t,z in flags.items() if z),strong=strong,slow=slow,meaningful=strong or slow)
   for w in [5,15,30,45,60,90,120,180,375]:
    change=c[w:]/c[:-w]-1 if w<375 else c[-1]/c[:-1]-1
    h=int(np.argmax(abs(change)));end=h+w if w<375 else 375
    windows.append(dict(day=d,index=idx,window=w,up=100*max(change),down=-100*min(change),start=ts(h),end=ts(end),atr=abs(c[end]-c[h])/atr,eff=abs(c[end]-c[h])/max(.001,sum(abs(diff[h:end])))))
   for cut in [.25,.5,.75,1,1.25,1.5,2]:rec['above'+str(cut)]=move>=cut
   rows.append(rec)
 save('all_session_directional_analysis',rows);save('direction_windows',windows)
def setup():
 global prior,folders
 prior={};folders={}
 for idx in u.INDICES:
  for file in (u.base/idx).glob('*/contracts.json.gz'):
   first,last,expiry=file.parent.name.split('_')
   for d in days:
    if first<=d<=last:folders[idx,d]=file.parent
  raw=pd.DataFrame([z[:5] for file in sorted((u.base/idx).glob('spot*gz')) for z in sorted(u.cache(file,None)) if '09:15'<=z[0][11:16]<'15:30'],columns=['t','o','h','l','c'])
  for d,z in raw.groupby(raw.t.str[:10]).agg(h=('h','max'),l=('l','min'),c=('c','last')).shift().iterrows():prior[idx,d]=z
if stage=='prep':baseline();setup();market()


u.calls=0;u.audit=[]
@lru_cache(300)
def prices(path):
 for q in [path,old/'supplement'/path.relative_to(u.base),p.old/'supplement'/path.relative_to(u.base)]:
  if q.exists():return b.original_series(q)
 return b.supplemental(path)
u.series=prices
def pathof(s,o):return s.folder/(u.quote(o['instrument_key'],safe='')+'.json.gz')
def sig(idx,d,m,sign):
 f=r.frames[idx,d,5];t=pd.Timestamp(d+' 09:15')+m*M;prev=prior[idx,d];P=sum(prev)/3
 flip=next((pd.Timestamp(dt) for dt,z in zip(f.index[m//5:],f.dir.iloc[m//5:]) if z==-sign),t+(365-m)*M)
 return NS(idx=idx,day=d,t=t,e=t,start=m,side='CE' if sign==1 else 'PE',sign=sign,pivot=2*P-(prev.l if sign==1 else prev.h),spot=spot(idx,d)[3][m-1],key=idx+' '+str(t),folder=folders[idx,d],flip=min(flip,t+(365-m)*M))
def strikes(s):
 q=sorted([o for o in b.contracts(s.folder) if o['instrument_type']==s.side],key=lambda o:o['strike_price'])
 j=min(range(len(q)),key=lambda i:abs(q[i]['strike_price']-s.spot))
 return [q[j],q[j-s.sign],q[j+s.sign]]
def fetch():
 setup();todo=set()
 for d in days:
  for idx in u.INDICES:
   if idx=='SENSEX' and d in k.expiry:continue
   for sign in [1,-1]:
    s=sig(idx,d,15,sign)
    for o in strikes(s):todo.add(pathof(s,o))
 todo=sorted(q for q in todo if not any(j.exists() for j in [q,old/'supplement'/q.relative_to(u.base),p.old/'supplement'/q.relative_to(u.base),out/'supplement'/q.relative_to(u.base)]))
 print('missing ATM strikes',len(todo))
 from concurrent.futures import ThreadPoolExecutor
 with ThreadPoolExecutor(4) as worker:
  for j,_ in enumerate(worker.map(lambda path:len(prices(path)),todo)):
   if j%100==0:print(j)
if stage=='fetch':fetch()


if stage=='show':
 p.pivots();s=p.signals[0];print(s.key,s.t,s.start,r.frames[s.idx,s.day,5].columns,r.frames[s.idx,s.day,5].index[:2],x.b.parents['T10'],b.VI.index[:1])
 import inspect
 for f in (u.original,a.fixed,b.vol,p.v.p.kingmaker_entry_side):print(inspect.getsource(f))

def build():
 setup();p.pivots();rows=[];cand={}
 originals={s.key for s in p.signals};observed=set()
 for idx in u.INDICES:
  f=pd.concat([r.frames[idx,d,5] for d in days]).copy()
  H,L,C=f.high,f.low,f.close
  f['ema20']=C.ewm(span=20,adjust=False).mean();f['slope']=f.ema20.diff(3)
  f['eff']=C.diff(14).abs()/C.diff().abs().rolling(14).sum()
  U,D=H.diff(),-L.diff();sm=lambda q:q.ewm(alpha=1/14,adjust=False).mean()
  A,B=sm(U.where((U>D)&(U>0),0)),sm(D.where((D>U)&(D>0),0))
  f['adx']=sm(100*abs(A-B)/(A+B));f['expand']=((f.upper-f.lower)/f.mid).diff()>0
  f['rev']=f.dir.diff().abs()==2;f['turns']=f.rev.rolling(14).sum()
  for d,g in f.groupby('day'):
   prev=prior[idx,d];P=sum(prev)/3;R,S=2*P-prev.l,2*P-prev.h
   O,h,l,c,_=spot(idx,d);exp=idx=='SENSEX' and d in k.expiry
   origin=None;bars=list(g.itertuples())
   for j,z in enumerate(bars):
    m=5*(j+1);t=pd.Timestamp(z.Index);w=bars[j-1];v=b.vol(t);V=v['vix'];sg=int(z.dir);price=z.close
    key=idx+' '+str(t);rules=set();age=-1
    if z.rev:origin=z;start=j;used=set();mx=mn=peak=0
    if origin:
     age=j-start;dist=sg*(price-origin.close);mx=max(mx,100*dist/origin.close);mn=min(mn,dist/origin.atr);peak=max(peak,dist)
    st=int(z.production_dir);side=1 if price>z.mid else -1
    bb=price>z.upper or price<z.lower;rs=side*(z.rsi-50)>5;trend=side==st and side*(price-z.production)>0
    pv=side*(price-(R if side>0 else S))>0
    checks=dict(VIX=V>=12,pivot=pv,RSI=rs,BB=bb,ST=trend,window=m<330,expiry=not exp)
    block=[k for k,q in checks.items() if not q]
    if bb and rs and trend and m<330 and not exp:observed.add(key)
    if not exp and m<330:
     if key in originals:
      if V>=12:rules.add('D12')
      if pv:
       rules.add('NoVIX')
       if V>=12:rules.add('D0')
     if len(block)==1 and block[0] in ['RSI','ST','BB']:
      nm={'RSI':'NoRSI','ST':'NoST','BB':'D13'}[block[0]]
      if side==sg:rules.add(nm)
      else:cand[key+' alt']=(idx,d,m,side,[nm])
     if origin:
      good=sg*(price-z.open)>0 and sg*(price-w.close)>0
      if age==0:
       rules.add('D1')
       for name,test in zip(['D2','D3','D8','D9','D10','D11'],[sg*(z.rsi-50)>0,sg*(z.rsi-50)>5,sg*z.slope>0,j and z.adx>w.adx,z.eff>.35,z.expand]):
        if test:rules.add(name)
      if 0<age<=15 and mn>=-1 and good:
       if age==1:rules.add('D4')
       for tol in [.05,.10,.15,.20,.25,.30]:
        if mx<=tol:rules.add('Tol'+str(tol))
       if mx*origin.close/100<=origin.atr:
        for tol in [.25,.5,.75,1]:
         if mx*origin.close/100<=origin.atr*tol:rules.add('ATR'+str(tol))
       if mx<=.25:
        rules.add('D5')
        if sg*(c[m-1]-O[m-1])>0:
         rules.add('D6')
         for n in [3,5,10,15]:
          if age<=n:rules.add('Mem'+str(n))
        if V>=12 and sg*(z.rsi-50)>5 and sg*(price-(R if sg>0 else S))>0:rules.add('D14')
      if age>=3 and age<=15 and good and mn>=-1 and mx<=.75 and sg*(w.close-w.open)<0 and peak>0:
       q=bars[j-2];level=origin.high if sg>0 else origin.low;touch=w.low if sg>0 else w.high
       for nm,test in zip(['D7','PB9','PB20','PBatr','PBlevel','PBhl'],[sg*(price-(w.high if sg>0 else w.low))>0,sg*(touch-w.ema9)<=0,sg*(touch-w.ema20)<=0,peak-sg*(w.close-origin.close)>=.5*z.atr,sg*(touch-level)<=0<sg*(price-level),sg*(touch-(q.low if sg>0 else q.high))>0]):
        if test:rules.add(nm)
      repeat={'D0','D12','NoVIX','D13','NoST','NoRSI'}
      rules-=used;used|=rules-repeat
     if rules:cand[key]=(idx,d,m,sg,sorted(rules))
    rows.append(dict(day=d,index=idx,key=key,time=t,minute=m,sign=sg,vix=V,rising=v['vix5']>0,atrup=j>0 and z.atr>w.atr,body=abs(price-z.open)/max(.01,z.high-z.low),orb=m>15 and sg*(price-(max(h[:15]) if sg>0 else min(l[:15])))>0,R=R,S=S,distance=sg*(price-(R if sg>0 else S)),age=age,origin=origin.Index if origin else '',blocked=' '.join(block),rules=' '.join(sorted(rules)),**checks,**{n:getattr(z,n) for n in 'open high low close atr adx eff slope expand rev turns upper lower rsi production'.split()},st_line=z.ST))
 print('match',len(observed^originals),len(cand));save('bars',rows);write('candidates.json',json.dumps(cand))
if stage=='build':build()

def options():
 setup();loaded={};errors=[]
 orig=u.cache
 u.cache=lambda path,fn:bcontract(path) if path.name=='contracts.json.gz' else orig(path,fn)
 @lru_cache(None)
 def bcontract(path):return orig(path,None)
 def get(s):
  try:u.hydrate(s)
  except RuntimeError as e:
   if 'no bracket' not in str(e):raise
   errors.append(dict(key=s.key,error='no bracket'));return
  if s.gaps:errors.append(dict(key=s.key,error=s.gaps))
  loaded[s.key]=s
 for d in days:
  for idx in u.INDICES:
   if idx=='SENSEX' and d in k.expiry:continue
   for sign in [1,-1]:
    s=sig(idx,d,15,sign);s.key+=' audit'+s.side;get(s)
 for key,(idx,d,m,sg,rr) in json.loads((out/'candidates.json').read_text()).items():
  if ('C',key) in x.lookup:continue
  s=sig(idx,d,m,sg);s.key=key;get(s)
 save('coverage_errors',errors);save('selection',u.audit)
 with (out/'options.tmp').open('wb') as file:pickle.dump(loaded,file)
if stage=='options':options()

exits={'XP6':'P6-R','X10':'X10','X15':'X15','X20':'T10','XBE':'XBE','Xatr':'Xatr','Xst':'Xst','Xtime':'Xtime'}
x.b.parents.update(X10=dict(arm=10,lock=5,pct=50,n=3),X15=dict(arm=15,lock=7.5,pct=50,n=3),XBE=dict(arm=15,lock='cost',pct=50,n=3),Xatr=dict(vol='atr',pct=50,n=3),Xst=dict(pct=1e6,n=3),Xtime=dict(pct=0,n=15))
def loadopts():
 global bars,groups,allrules
 setup();p.pivots()
 with (out/'options.tmp').open('rb') as f:
  for key,s in pickle.load(f).items():x.lookup['C',key]=s
 bars=read('bars').fillna({'rules':''}).set_index('key',drop=False);groups=collections.defaultdict(list)
 allrules=set()
 for key,(idx,d,m,sg,rules) in json.loads((out/'candidates.json').read_text()).items():
  s=x.lookup.get(('C',key));z=bars.loc[key.removesuffix(' alt')];rr=set(rules)
  if s:
   s.vix=z.vix;assert s.sign==sg and abs(s.spot-z.close)<.00001
  if 'D0' in rr:rr.update(['D13','NoST','NoRSI','D14'])
  if 'D6' in rr:
   if m>=75:rr.add('D16')
   if z.vix<12:
    rr.update(['L1','L5','D15'])
    if z.eff>.35:rr.add('L3')
    if z.rising:rr.add('L4')
  if 'D7' in rr and z.vix<12:rr.add('L2')
  groups[d].append((m,idx,key,s,rr));allrules.update(rr)
 for g in groups.values():g.sort(key=lambda item:item[:3])
@lru_cache(None)
def candidates(rule):
 q=collections.defaultdict(list)
 mix=rule.startswith('H') or rule in ['D17','D18']
 select={'H1':'L1','H9':'D7','H10':'D12'}.get(rule,'D6' if mix or rule in exits else rule)
 cut=dict(zip(['H'+str(i) for i in range(2,8)],[45,75,105,135,165,225])).get(rule,0)
 for d,g in groups.items():
  for m,idx,key,s,rr in g:
   primary='D0' in rr and mix
   if primary or (select in rr and m>=cut):q[d].append((m,not primary,idx,key,s))
  q[d].sort(key=lambda row:row[:4])
 return q
def sim(rule,cap,bp=25,e=0,l=0):
 if rule in bench:
  n,key=bench[rule];c=p.cfg[key]
  return p.replay(n,c if cap==2 else c[:-1]+(-1,),bp,e,l)
 rows=[];bad=miss=0;cash=100000;size=1 if rule=='L5' else 2
 for d,g in candidates(rule).items():
  last=-1;num=0;pnl=0
  for m,secondary,idx,key,s in g:
   if m<=last or (secondary and rule in ['H8','D18'] and not num):continue
   last=m+e
   if not s or s.gaps:miss+=1;continue
   s.q=s.q*size//2
   why=u.original(s,e,cash,bp/10000);s.q=s.q*2//size
   if why:bad+=int(why=='cash');miss+=1;continue
   if rule=='Xatr' and not hasattr(s,'tr'):
    cl=np.r_[s.open[0],s.close[:-1]]
    s.tr={7:pd.Series(np.maximum(s.high,cl)-np.minimum(s.low,cl)).rolling(7).mean().values};s.sig=s.close*0
   z=b.execute(key,e,exits.get(rule,'T10'),False,999,bp,l,size,round(k.limit(d)+pnl,2))
   assert z['debit']<=cash and z['entry']<z['exit']
   cash+=z['net'];pnl+=z['net'];num+=1;last=m+z['j']
   rows.append(dict(z,number=num,vix=s.vix,day_net=pnl,secondary=secondary))
   if num>=cap or z['reason']=='daily' or pnl<=-k.limit(d):break
 return rows,bad,miss
def decorate(t,rule,cap):
 for z in t:
  s=x.lookup['C',z['key']];i,j=z['i'],z['j'];cfg=x.b.parents[exits.get(rule,bench.get(rule,['T10'])[0])]
  high=max(s.high[i:j]);h=100*(high/z['buy']-1)
  z.update(rule=rule,cap=cap,month=s.day[:7],peak_pct=h,d_active=high>=z['buy']*(1+cfg.get('pct',40)/100),armed=h>=cfg.get('arm',15 if 'vol' in cfg else 1e6)-1e-8,minutes=j-i,appreciation=100*(z['sell']/z['buy']-1))
def run():
 loadopts();daily=[];ledger=[];board=[];stress=[];disp=[]
 for cap in [1,2]:
  ref=sim('D0',cap)[0]
  rules=list(bench)+sorted(allrules-set(bench))+list(exits)+['D17','D18']+['H'+str(i) for i in range(1,11)]
  for rule in rules:
   t,bad,miss=sim(rule,cap);decorate(t,rule,cap);ledger+=t
   ids={z['key'] for z in t};baseids={z['key'] for z in ref}
   for z in ref:
    if z['key'] not in ids:
     hit=any(h['entry']<=z['entry']<=h['exit'] for h in t)
     disp.append(dict(cap=cap,rule=rule,key=z['key'],profit=z['net'],overlap=hit))
   z,y,c=b.metrics(t,ref,bad);N=len(t);active=sum(c>0);wins=sum(h['net']>0 for h in t);peak=sum(h['MFE'] for h in t)
   q=dict(cap=cap,rule=rule,starting=100000,ending=100000+z['net'],active=active,idle=123-active,wins=wins,losses=N-wins,winrate=100*wins/max(1,N),active_avg=z['net']/max(1,active),session_avg=y.mean(),median=np.median(y),streak=b.streak(np.array([h['net'] for h in t])),deployed=max([h['debit'] for h in t]+[0]),mean_debit=sum(h['debit'] for h in t)/max(N,1),capture=z['net']/peak if peak else None,ND=z['net']-z['exND'],low=sum(h['net'] for h in t if h['vix']<12),added_losses=sum(h['net']<0 and h['key'] not in baseids for h in t),added_wins=sum(h['net']>0 and h['key'] not in baseids for h in t),dd_change=z['dd']-b.draw(ref),fee_change=z['fees']-sum(h['fees'] for h in ref),profitable_days=sum(y>0),miss=miss,**{'days'+str(n):sum(y>=n) for n in (5000,10000,15000,20000)},**z)
   daily.extend(dict(cap=cap,rule=rule,day=d,net=h,count=n) for d,h,n in zip(days,y,c))
   grid=[(50,1,1)]
   if rule in [*bench,'D1','D5','D6','D7','L1','L2','H1','H3','H8','H9','H10']:
    grid=[(bp,i,j) for bp in [10,25,50,75,100] for i,j in [(0,0)]+[(i,j) for h in [1,2,3] for i,j in [(h,0),(0,h),(h,h)]]]
   for bp,i,j in grid:
    tt,rej,missing=sim(rule,cap,bp,i,j);net=sum(h['net'] for h in tt);loss=-sum(min(0,h['net']) for h in tt);keys={h['key'] for h in tt}
    stress.append(dict(cap=cap,rule=rule,bp=bp,entry_delay=i,exit_delay=j,trades=len(tt),net=net,retained=net/z['net'] if z['net'] else None,pf=1+net/loss if loss else None,dd=b.draw(tt),cash=rej,miss=missing,lost=len(ids-keys),new=len(keys-ids),overshoot=sum(h['overshoot'] for h in tt)))
    if (bp,i,j)==(50,1,1):q['stress']=net
   board.append(q);print(cap,rule,N,round(z['net']),round(z['dd']))
  save('complete_trade_ledger',ledger);save('complete_daily_pnl',daily);save('execution_stress_results',stress);save('displaced_original_trades',disp);save('final_strategy_leaderboard',pd.DataFrame(board).sort_values(['cap','net'],ascending=[True,False]))
if stage=='run':run()

def opps():
 loadopts();rows=[];paths=[]
 for (_,key),s in list(x.lookup.items()):
  audit=' audit' in key
  if not audit and ('D1' not in bars.at[key.removesuffix(' alt'),'rules'].split() and 'D6' not in bars.at[key.removesuffix(' alt'),'rules'].split() and 'D0' not in bars.at[key.removesuffix(' alt'),'rules'].split()):continue
  for name,o in [('KM',None)]+(list(zip(['ATM','ITM','OTM'],strikes(s))) if audit else []):
   q=copy(s)
   if o:
    q.key+=name;q.sym=o['trading_symbol'];q.strike=o['strike_price'];q.tick=o['tick_size']/100
    px=prices(pathof(q,o));arr=np.array([px.get(str(t)[:16],[np.nan]*5) for t in [q.t-M]+q.times],float)
    q.open,q.high,q.low,q.close,q.volume=arr[1:].T;q.volprev=arr[:-1,4];q.gaps=not np.isfinite(arr[:,:4]).all()
    x.lookup['C',q.key]=q
   fail=u.original(q,0,100000,.0025) or ('gap' if q.gaps else '')
   rec=dict(day=s.day,index=s.idx,side=s.side,entry=s.t,key=key,mode='09:30' if audit else 'signal',kind=name,symbol=q.sym,expiry=q.expiry,rejection=fail)
   if not fail:
    z=b.execute(q.key,0,'T10',False,999,25,0,2,k.limit(s.day));j=int(np.argmax(q.high[:-1]));best=q.high[j];buy=z['buy'];pct=100*(best/buy-1)
    rec.update(buy=buy,debit=z['debit'],peak=best,peak_bar=q.times[j],minutes=j,adverse_pct=100*(min(q.low[:j+1])/buy-1),potential_pct=pct,gross=(best-buy)*q.q,net=z['net'],exit=z['exit'],reason=z['reason'],**{'reach'+str(n):pct>=n for n in [10,15,20,30,40,50,75,100,150,200]})
    if name=='KM':paths.append(dict(key=key,prices=json.dumps(q.open.tolist())))
   rows.append(rec)
 save('option_premium_opportunities',rows);save('paths',paths)
if stage=='opps':opps()


def data():
 global T,Y,B,G,A,O,base
 T=read('complete_trade_ledger');Y=read('complete_daily_pnl');B=read('final_strategy_leaderboard');G=read('bars').fillna({'rules':'','blocked':''});A=read('all_session_directional_analysis');O=read('option_premium_opportunities')
 base=T.query("cap==1 and rule=='D0'")
def audit():
 data();q=base.set_index('day');rows=[];no=[];blocked=[];mo=[]
 for d,g in G.groupby('day'):
  a1=A[A.day==d];op=O[O.day==d];valid=op[op.net.notna()]
  t=q.loc[d] if d in q.index else None
  cnt=g.blocked.str.split().explode().value_counts()
  sole=g.blocked.value_counts()
  reasons=[n for n in ['VIX','pivot','RSI','BB','ST','window','expiry'] if sole.get(n,0)]
  allpass=g[g.blocked=='']
  cause=' + '.join(reasons) or 'multiple'
  if len(allpass):cause='execution'
  if t is None:
   rec=dict(day=d,NIFTY=a1.move.iloc[0],SENSEX=a1.move.iloc[1],up=a1.up.max(),down=a1.down.max(),vix_min=g.vix.min(),vix_max=g.vix.max(),vix_first=g.vix.iloc[0],expiry=d in k.expiry,capital=100000+base[base.day<d].net.sum(),reversals=g.rev.sum(),qualifying=len(allpass),reason=cause,directional=a1.meaningful.any(),option_rows=len(valid),**{'blocked_'+n:cnt.get(n,0) for n in ['VIX','pivot','RSI','BB','ST','window','expiry']})
   for side in ['CE','PE']:
    z=valid[valid.side==side].sort_values('potential_pct',ascending=False)
    if len(z):rec.update({side:h for side,h in zip([side+'_pct',side+'_entry',side+'_peak',side+'_symbol',side+'_net'],z.iloc[0][['potential_pct','entry','peak_bar','symbol','net']])})
   for n in ['D1','D6','D7','L3','D16','H3','NoVIX','D12','D13','NoRSI','NoST']:rec[n]=Y[(Y.cap==1)&(Y.day==d)&(Y.rule==n)].net.sum()
   no.append(rec)
  for _,z in a1.iterrows():
   idx=z['index'];v=g[g['index']==idx];same=t is not None and t['index']==idx
   side='CE' if z.direction==1 else 'PE'
   track=v[(v.time>=z.begin)&(v.time<z.end)&(v.sign==z.direction)]
   det=track[track.rev];alt=track.loc[track.rules.str.split().map(lambda a:'D6' in a)]
   match=same and t.side==side
   timing='flat' if t is None else 'other index' if not same else 'opposite' if not match else 'exited before' if t.exit<=z.begin else 'late' if t.entry>=z.end else 'before' if t.entry<=z.begin else 'early' if (pd.Timestamp(t.entry)-pd.Timestamp(z.begin))/M<=z.duration/2 else 'second half'
   hit=timing in ['before','early','second half']
   rec=dict(day=d,index=idx,side=side,month=d[:7],regime=z.regime,move=z.move,begin=z.begin,end=z.end,meaningful=z.meaningful,slow=z.slow,participated=same,pnl=t.net if same else 0,captured=hit,early_exit=hit and t.exit<z.end,timing=timing,first_flip=next(iter(det.time),''),first_D6=next(iter(alt.time),''),first_trend=next(iter(track.time),''),blocks='|'.join(track.blocked.value_counts().index[:3]),expiry=not v.expiry.iloc[0],cap_used=t is not None and t.entry<z.end,median_vix=v.vix.median(),reason=cause)
   rows.append(rec)
   if z.meaningful and not hit:mo.append(rec)
 a1=pd.DataFrame(rows);miss=pd.DataFrame(mo).sort_values('move',ascending=False);n=pd.DataFrame(no)
 save('no_trade_55_day_audit',n);save('missed_directional_opportunities',miss);save('market_regime_classification',a1)
 save('regime_monthly',a1.groupby(['month','regime']).agg(count=('day','size'),traded=('participated','sum'),pnl=('pnl','sum')).reset_index())
 save('capture_monthly',a1[a1.meaningful].groupby('month').captured.agg(['size','sum','mean']).reset_index())
 for name,rule in zip(['VIX','pivot','BB','RSI','ST','window','expiry'],['NoVIX','D12','D13','NoRSI','NoST',None,None]):
  w=G[G.blocked==name];h=miss.merge(w[['index','day','time']],on=['index','day']);h=h[(h.time>=h.begin)&(h.time<h.end)]
  for cap in [1,2]:
   z=B[(B.cap==cap)&(B.rule==rule)]
   blocked.append(dict(name=name,cap=cap,any_block=G.blocked.str.split().map(lambda a:name in a).sum(),sole=len(w),directional_days=h.day.nunique(),avg_move=h.drop_duplicates(['day','index']).move.mean(),**(z.iloc[0][['net','delta','added_losses','added_wins','dd']].to_dict() if len(z) else {})))
 save('indicator_blocking_analysis',blocked)
 print('no',len(no),n.directional.sum(),(n.D6>=5000).sum(),(n.D6>0).sum(),n.D6.sum(),n.reason.value_counts().to_dict())
 print(a1[a1.meaningful].groupby(a1.month<'2026-11').agg({'captured':['sum','size'],'day':'nunique','slow':'sum'}))
 print('slow missed',miss.slow.sum(),len(miss));print('ops',O.rejection.value_counts())
if stage=='audit':audit()



def stats73():
 data();rng=np.random.default_rng(730);res=[];wf=[]
 for cap,g in Y.groupby('cap'):
  y=g.pivot(index='day',columns='rule',values='net');d=(y.T-y.D0).T
  ix=(rng.integers(0,len(y),(10000,25,1))+np.arange(5)).reshape(10000,-1)[:,:len(y)]%len(y)
  boot=np.array([np.bincount(row,minlength=len(y)) for row in ix])@d.values
  monthly=y.groupby(y.index.str[:7]).sum()
  for j,n in enumerate(y):
   arr=boot[:,j];q=d[n];delta=q.sum();lo,hi=np.quantile(arr,[.025,.975]);pval=(1+sum(abs(arr-delta)>=abs(delta)-.00001))/10001
   res.append(dict(cap=cap,rule=n,delta=delta,lower=lo,upper=hi,under=(arr<0).mean(),paired_positive=sum(q>0),paired_negative=sum(q<0),paired_mean=q.mean(),p=pval,bonferroni=min(1,pval*(len(y.columns)-1)*2),exAS=y.loc[~y.index.str[5:7].isin(['08','09']),n].sum(),ex8jul=y.loc[y.index!='2026-07-08',n].sum(),**{'omit'+m:y[n].sum()-monthly.at[m,n] for m in monthly.index}))
  for i,m in enumerate(monthly.index[1:],1):
   train=monthly.iloc[:i].sum();sel=train.idxmax()
   for n in y:wf.append(dict(cap=cap,month=m,rule=n,train=train[n],selected=n==sel,test=monthly.at[m,n],vs_D0=monthly.at[m,n]-monthly.at[m,'D0']))
 save('walk_forward',wf);save('statistical_robustness',res)
 for nm,pat in [('secondary_strategy_results','D'),('combined_portfolio_results','H|D0'),('adaptive_delayed_entries','D[456]$|Tol|ATR|Mem'),('pullback_continuation_analysis','D7|PB|H9'),('exit_tests','X|D6')]:save(nm,B[B.rule.str.match(pat)])
 save('supertrend_reversal_analysis',G[G.rev]);save('parameter_stability',B[B.rule.str.match('H[2-7]$|ATR|Mem|Tol')])
 low=B[B.rule.str.startswith('L')].copy();low['test']=low.rule
 for n,cap in [('L6',None),('L7',1),('L8',2)]:
  v=low[low.rule=='L1'];low=pd.concat([low,(v if not cap else v[v.cap==cap]).assign(test=n)])
 save('low_vix_opportunities',pd.concat([low,pd.DataFrame([dict(cap=c,test='L0',trades=0,net=0,dd=0) for c in [1,2]])]))
 for c,z in B.groupby('cap'):save('leaderboard_'+str(c),z)
 T['key0']=T.key.str.replace(' alt','',regex=False)
 t=T.merge(G[['key','adx','eff','atr','vix','rising','atrup','expand','slope','body','turns','orb','age','sign']].rename(columns={'key':'key0','vix':'signalV'}),on='key0',how='left')
 t['band']=pd.cut(t.vix,[0,10,10.5,11,11.5,11.75,12,13,15,100],right=False)
 t['slope_ok']=t.slope*t.sign>0
 t=t.merge(A[['day','index','slow','move','regime','direction']],on=['index','day'])
 z=t.groupby(['cap','rule','band'],observed=False).net.agg(['size','sum','mean']).reset_index();z['insufficient']=z['size']<20;save('vix_bands',z)
 l=t[t.vix<12];save('low_vix_features',l.groupby(['cap','rule',l.net>0])['rising atrup expand eff slope_ok body turns orb slow age'.split()].mean().reset_index())
 rows=[];att=[];decomp=[]
 for (cap,n),z in t.groupby(['cap','rule']):
  for mon in sorted(set(d[:7] for d in days))+['early','late']:
   ds=[d for d in days if (d[:7]==mon or mon=='early' and d<'2026-11' or mon=='late' and d>='2026-11')]
   g=z[z.day.isin(ds)];q=dict(cap=cap,rule=n,period=mon,D_active=g.d_active.sum(),armed=g.armed.sum(),net=g.net.sum(),trades=len(g))
   for reason in ['D','lock','ATR','SuperTrend','daily','squareoff','pivot']:
    h=g.net[g.reason==reason];q[reason+'_count']=len(h);q[reason+'_net']=h.sum();q[reason+'_avg']=h.mean()
   for level in [10,20,30,40,50,75,100]:q['reach'+str(level)]=(g.peak_pct>=level).sum()
   rows.append(q)
   if n not in bench and n not in ['H8','H3','D6','NoVIX']:continue
   for tag,h in [('all',g)]+[(str(v),g[g[field]==v]) for field in ['index','side','number'] for v in t[field].unique()]:
    y=h.net;win=y[y>0];loss=y[y<0];N=len(h);active=h.day.nunique()
    att.append(dict(cap=cap,rule=n,period=mon,split=tag,sessions=len(ds),active=active,idle=len(ds)-active,trades=N,winners=len(win),losers=len(loss),winrate=len(win)/N if N else None,avg_win=win.mean(),avg_loss=loss.mean(),median_win=win.median(),median_loss=loss.median(),pf=-win.sum()/loss.sum() if len(loss) else None,expectancy=y.mean(),gross_profit=win.sum(),gross_loss=loss.sum(),net=y.sum(),per_session=y.sum()/len(ds),fees=h.fees.sum(),slip=h.slip.sum(),dd=b.draw(h.to_dict('records')),minutes=h.minutes.mean(),move=h.move.mean(),premium=h.appreciation.mean(),mfe=h.MFE.mean(),mae=h.MAE.mean(),capture=y.sum()/h.MFE.sum() if h.MFE.sum() else None,vix=h.vix.mean(),vix_expansion=(h.vix-h.day.map(b.Vdaily.open).astype(float)).mean(),atr=h.atr.mean(),adx=h.adx.mean(),eff=h.eff.mean()))
  def terms(g):
   y=g.net+g.fees+g.slip;win=y[y>0];loss=y[y<=0]
   return [len(g),len(win)/max(1,len(g)),sum(win.clip(upper=10000))/max(1,len(win)),sum(loss)/max(1,len(loss)),sum((win-10000).clip(lower=0)),-g.fees.sum(),-g.slip.sum()]
  def val(n,w,a,l,tail,fees,slip):return n*(w*a+(1-w)*l)+tail+fees+slip
  start=terms(z[z.month<'2026-11']);end=terms(z[z.month>='2026-11'])
  for i,label in enumerate(['frequency','winrate','average_win_capped','average_loss','excess_over_10k','fees','slippage']):
   before=val(*start);start[i]=end[i];decomp.append(dict(cap=cap,rule=n,term=label,delta=val(*start)-before))
 save('additive_bridge',decomp);save('rule_d_monthly_contribution',rows);save('monthly_performance_attribution',att)
 save('market_attribution',t.groupby(['cap','rule','month','index','regime','band'],observed=True).agg(net=('net','sum'),mfe=('MFE','sum'),giveback=('giveback','sum'),trades=('net','size')).reset_index())
if stage=='stats73':stats73()


def check():
 data()
 z=read('monthly_performance_attribution');print(z.query("cap==1 and rule=='D0' and split=='all' and period in ['early','late']").T)
 print(read('additive_bridge').query("cap==1 and rule=='D0'"))
 print(read('rule_d_monthly_contribution').query("rule in ['D0','NoVIX','H8'] and period in ['early','late']")[['period','rule','cap','trades','D_count','D_active','D_net','reach20','net']].to_string(index=False))
 print(A.groupby(A.month<'2026-11')[['move','turns','eff','meaningful']].mean())
 print(read('execution_stress_results').query("rule in ['D0','H8','H3','Open','Buffer','Recheck']").groupby(['cap','rule']).net.agg(['min','max']))
 print(read('displaced_original_trades').query("rule=='H8'"))
 print(B.query("rule in ['H8','D0','H3','L3','D6','L1','D7','Open','Buffer']")[['cap','rule','active','trades','profitable_days','net','dd','ex10','stress']].to_string(index=False))
 print('h8 monthly',B.query("rule=='H8'").iloc[:,-8:])
 print('hash diff',set(hashes().items())^set(json.loads((out/'hashes_before.json').read_text()).items()))
 print('early',sum(any((G.day==z.day)&(G['index']==z['index'])&(G.sign==(1 if z.side=='CE' else -1))&G.rev&(G.time<z.entry)) for _,z in base.iterrows()))
 print('flat',read('no_trade_55_day_audit')[['D1','D6','D7','H3','D16']].agg(['sum','max']))
if stage=='check':check()

def panel(title,series,height=155,candles=None,markers=[],scatter=False):
 colors=['#098578','#a24c1a','#5361b0','#bb4884','#50768e','#828c24']
 vals=np.concatenate([np.asarray(v,float) for v in series.values()]);lo,hi=np.nanmin(vals),np.nanmax(vals)
 if candles is not None:lo=min(lo,candles.low.min());hi=max(hi,candles.high.max())
 X=lambda j:85+840*j/max(1,len(next(iter(series.values())))-1)
 Y=lambda v:height-22-(height-59)*(v-lo)/max(.001,hi-lo)
 s=f'<svg viewBox="0 0 955 {height}"><text x="8" y="17">{title}</text>'
 for v in [lo,hi]:
  y=Y(v);s+=f'<path d="M80 {y}H930" stroke="#dbe4ec"/><text x="2" y="{y+4}">{v:,.2f}</text>'
 if candles is not None:
  for j,(_,w) in enumerate(candles.iterrows()):
   x0=X(j);col=colors[int(w.close<w.open)];s+=f'<path stroke="{col}" d="M{x0} {Y(w.low)}V{Y(w.high)}"/><path stroke="{col}" stroke-width="6" d="M{x0} {Y(w.open)}V{Y(w.close)}"/>'
 for i,(name,v) in enumerate(series.items()):
  col=colors[i];s+=f'<text fill="{col}" x="{390+i*90}" y="17">{name}</text>'
  pts=' '.join(f'{X(j):.1f},{Y(a):.1f}' for j,a in enumerate(v) if np.isfinite(a))
  s+=f'<polyline points="{pts}" stroke="{col}" stroke-width="1.7" fill="none"/>'
 for j,name in markers:
  s+=f'<path stroke="#263345" stroke-dasharray="3 3" d="M{X(j)} 26V{height-20}"/><text x="{X(j)-13}" y="{height-4}">{name}</text>'
 return s+'</svg>'
def heat(title,z):
 s='<h3>'+title+'</h3><table><tr><td></td>'+''.join('<th>'+str(a)+'</th>' for a in z)+'</tr>'
 mx=np.nanmax(abs(z.values)) or 1
 for lab,g in z.iterrows():
  s+='<tr><th>'+str(lab)+'</th>'+''.join(f'<td style="background:rgba({("0,162,135" if a>=0 else "235,90,50")},{.08+.53*abs(a)/mx:.3f})">{a:,.0f}</td>' for a in g)+'</tr>'
 return s+'</table>'
def dashboard():
 data();m=read('market_regime_classification');paths=read('paths').set_index('key');cases=[]
 css='<meta charset="utf-8"><meta name="viewport" content="width=device-width"><style>body{max-width:1050px;margin:auto;padding:3%;font:16px/1.4 system-ui;color:#182839;background:#f4f7fa}svg,table,section{background:white;width:100%;border-radius:8px;margin:5px 0}table{font:14px monospace;text-align:right}td,th{padding:7px}th{cursor:pointer}select,input,button{padding:9px;border:1px solid #abc;border-radius:5px}svg{font:12px system-ui}small{color:#426078}div{overflow:auto}h2{margin-top:34px}</style>'
 for i,(_,z) in enumerate(read('missed_directional_opportunities').head(15).iterrows()):
  idx=z['index'];d=z.day;g=G[(G.day==d)&(G['index']==idx)]
  n=f'{i+1:02} · {d} {idx} {z.side} · {z.move:.2f}%'
  trade=T[(T.rule=='D6')&(T.day==d)&(T.cap==1)&(T['index']==idx)&(T.side==z.side)]
  key=trade.key.iloc[0] if len(trade) else idx+' '+d+' 09:30:00 audit'+z.side
  q=O[(O.key==key)&(O.kind=='KM')].iloc[0] if key in paths.index else None;marks=[(j,'T') for j,v in enumerate(g.blocked) if not v]
  msg='D6 standalone' if len(trade) else 'No same-side D6 trade on this index. Showing the fixed 09:30 reference only'
  body=f'<h2>{n}</h2>{z.begin[-8:]} – {z.end[-8:]} · {z.timing} · T marks eligible original signals. Five-minute bars end 09:20–15:30.'
  if key in paths.index:
   t0=int((pd.Timestamp(q.entry)-pd.Timestamp(d+' 09:15'))/M);t1=t0+int((pd.Timestamp(q.exit)-pd.Timestamp(q.entry))/M)
   marks.extend([(t0/5-1,'E'),(t1/5-1,'X')])
   premium=np.full(371,np.nan);premium[t0-5:361]=json.loads(paths.at[key,'prices'])
   foot=f'{msg} · {q.symbol} · E {q.entry[-8:]} · X {q.exit[-8:]} · ₹{q.net:,.2f}'+panel('Option opens',{'₹':premium},150,markers=[(t0-5,'E'),(t1-5,'X')])
  else:foot='No eligible premium reference under expiry or volume restrictions.'
  body+=panel('Underlying',dict(ST=g.st_line,BBhigh=g.upper,BBlow=g.lower,R1=g.R,S1=g.S),320,g,marks)+panel('RSI',{'RSI':g.rsi},110)+panel('India VIX',{'VIX':g.vix},110)+foot
  write(f'miss_{i+1:02}.html',css+body);cases.append((n,body))
 html=css+'<title>KINGMAKER 7.3</title><small>DEVELOPMENT REPLAY  /  JUN–DEC 2026  /  ₹1 LAKH</small><h1>Directional opportunity study</h1><a href="KINGMAKER_PHASE7_3_FINAL_REPORT.md">Report</a> · <a href="complete_trade_ledger.csv">Trades</a> · <a href="no_trade_55_day_audit.csv">55 skipped days</a><p><select id="cap"><option value="1">No re-entry</option><option value="2">One re-entry</option></select> <input id="query" placeholder="Filter rules"> Click a heading to sort.</p>'
 for cap in [1,2]:
  z=B[B.cap==cap];cols='rule net dd trades wins exND ND ex5 stress'.split()
  html+=f'<article data-cap="{cap}"><div style="max-height:370px">'+z[cols].to_html(index=False,float_format=lambda a:f'{a:.0f}',border=0)+'</div>'
  y=Y[Y.cap==cap].pivot(index='day',columns='rule',values='net')[['D0','Open','Buffer','H3','H8']].cumsum()
  html+=panel('Closing equity · ₹',dict(y+100000))+panel('Closing drawdown · ₹',dict(y-y.clip(lower=0).cummax()))
  st=read('execution_stress_results');st=st[(st.cap==cap)&(st.entry_delay==st.exit_delay)&(st.rule.isin(y.columns))]
  html+=heat('Stress net ₹ · equal entry and exit delays in minutes',st.pivot(index=['rule','bp'],columns='entry_delay',values='net'))
  html+=heat('Low VIX · net ₹',z[z.rule.str.startswith('L')].set_index('rule')[['net','stress','ex5']])+'</article>'
 t=m[m.meaningful];html+=heat('Directional opportunities · instrument sessions',t.groupby(['index','month']).size().unstack())+heat('Participation and capture',t.groupby('month')[['participated','captured']].sum().T)
 html+=panel('Misses per day · June to December',{'missed':t[~t.captured].groupby('day').size().reindex(days,fill_value=0)})
 html+='<h3>India VIX vs largest move · %</h3><svg viewBox="0 0 940 240">'+''.join(f'<circle cx="{40+45*(v-10)}" cy="{210-65*h}" r="3" fill="#147d73" opacity=".55"><title>{d} VIX {v:.2f} · {h:.2f}%</title></circle>' for v,h,d in zip(m.median_vix,m.move,m.day))+'<text x="40" y="230">10</text><text x="490" y="230">20</text><text x="4" y="80">2%</text><text x="4" y="210">0%</text></svg>'
 rd=read('rule_d_monthly_contribution');html+=heat('Rule D · T10 net ₹',rd[(rd.rule=='D0')&rd.period.str.startswith('2026')].pivot(index='cap',columns='period',values='D_net'))
 html+=heat('Blocked bars',read('indicator_blocking_analysis').query('cap==1').set_index('name')[['any_block','sole']])+heat('Option capture · first T10 trades ₹',base.groupby('month')[['MFE','net','giveback']].sum().T)
 html+='<h2>Largest missed index moves</h2><select id="pick">'+''.join(f'<option value="{i}">{n}</option>' for i,(n,_) in enumerate(cases))+'</select>'+''.join(f'<section data-id="{i}">{s}</section>' for i,(_,s) in enumerate(cases))
 write('dashboard.html',html+"""<script>
function update(){document.querySelectorAll('article').forEach(a=>{a.hidden=a.dataset.cap!=cap.value;a.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.cells[0].innerText.toLowerCase().includes(query.value.toLowerCase()))});document.querySelectorAll('section').forEach(s=>s.hidden=s.dataset.id!=pick.value)}
document.querySelectorAll('thead th').forEach(h=>h.onclick=()=>{let b=h.closest('table').tBodies[0],i=h.cellIndex;h.dirn=-(h.dirn||1);[...b.rows].sort((r,s)=>h.dirn*r.cells[i].innerText.localeCompare(s.cells[i].innerText,'en',{numeric:true})).forEach(r=>b.append(r))});cap.onchange=query.oninput=pick.onchange=update;update()</script>""")
if stage=='dash':dashboard()





def extra():
 data()
 m=read('market_regime_classification');n=read('no_trade_55_day_audit')
 print('late',m[m.meaningful].timing.value_counts().to_dict())
 print('days early',m[(m.month<'2026-11')&m.meaningful].groupby('day').captured.any().value_counts())
 print('flat',n.H3.gt(0).sum(),n.H3.lt(0).sum(),n.H3.eq(0).sum(),n.H3.sum())
 print('high',B[(B.dd<=25000)].groupby('cap').head(2)[['cap','rule','net','dd']])
 print('VIX',T.query("rule=='NoVIX' and cap==2 and vix<12").net.agg(['size','sum']))
 print('trade',T.query("rule=='H8' and cap==2 and number==2").groupby('secondary').net.agg(['size','sum']))
 print('coverage',len(B),len(T),len(O))
 print('largest delta',Y.query("cap==2 and rule in ['H8','D0']").pivot(index='day',columns='rule',values='net').eval('H8-D0').nlargest(6))
 print('walk',read('walk_forward').query("selected").groupby('cap').test.sum())
 print('core ST mismatch',sum(G.sign*(G.close-G.production)<0))
 print('win days',n[['D1','D6','H3','D7']].gt(0).sum())
 for cap in [1,2]:
  t=T[T.cap==cap];z=t[t.rule=='D0']
  for rule in ['D18','H8']:
   cols=['day','key','entry','exit','net','buy','sell','symbol'];assert z[z.number==1][cols].reset_index(drop=True).equals(t[(t.rule==rule)&(t.number==1)][cols].reset_index(drop=True))
  print('matches',cap)
if stage=='extra':extra()

def detailed():
 loadopts();data()
 stress=read('execution_stress_results')
 rec=[];comp=[];impact=[]
 for cap in [1,2]:
  for rule in ['L3','D16','D4','H2','L5']:
   base0=T[(T.cap==cap)&(T.rule==rule)];ids=set(base0.key)
   for bp in [10,25,50,75,100]:
    for i,j in [(0,0)]+[(i,j) for h in [1,2,3] for i,j in [(h,0),(0,h),(h,h)]]:
     tt,rej,missing=sim(rule,cap,bp,i,j);net=sum(h['net'] for h in tt);loss=-sum(min(0,h['net']) for h in tt);keys={h['key'] for h in tt}
     rec.append(dict(cap=cap,rule=rule,bp=bp,entry_delay=i,exit_delay=j,trades=len(tt),net=net,retained=net/base0.net.sum(),pf=1+net/loss if loss else None,dd=b.draw(tt),cash=rej,miss=missing,lost=len(ids-keys),new=len(keys-ids),overshoot=sum(h['overshoot'] for h in tt)))
  for name in ['T10','P6-R']:
   tt,_,_=p.replay(name,p.cfg['V0'] if cap==2 else p.cfg['V0'][:-1]+(-1,))
   low=[h for h in tt if h['vix']<12];comp.append(dict(cap=cap,name=name,trades=len(low),net=sum(h['net'] for h in low)))
  ref=T[(T.rule=='D6')&(T.cap==cap)].set_index('key').net
  for rule in exits:
   test=T[(T.rule==rule)&(T.cap==cap)].set_index('key').net
   y=test.reindex(ref.index,fill_value=0)
   impact.append(dict(cap=cap,rule=rule,sacrifice=(ref-y)[ref>0].clip(lower=0).sum(),losses_avoided=(y-ref)[ref<0].clip(lower=0).sum(),large=(ref>=10000).sum(),retained=((ref>=10000)&(y>=10000)).sum(),extra=test[~test.index.isin(ref.index)].sum()))
 save('exit_effects',impact);save('low_vix_reconciliation',comp);print(comp)
 save('execution_stress_results',pd.concat([stress,pd.DataFrame(rec)]).drop_duplicates(['cap','rule','bp','entry_delay','exit_delay']))
 n=read('no_trade_55_day_audit');q=read('market_regime_classification')
 for idx in u.INDICES:
  g=q[q['index']==idx].set_index('day')
  for key in ['begin','end','first_flip','first_D6','regime','blocks','median_vix']:n[idx+'_'+key]=n.day.map(g[key])
 n['class']=n.reason.str.split().map(lambda a:'J' if len(a)>1 else {'VIX':'A','pivot':'B','multiple':'J','execution':'H'}.get(a[0],'J'))
 n.loc[~n.directional,'class']='K';save('no_trade_55_day_audit',n)
 outrows=[]
 for _,w in base.iterrows():
  s=x.lookup['C',w.key]
  for nm,o in zip(['ATM','ITM','OTM'],strikes(s)):
   path=pathof(s,o)
   if not any(j.exists() for j in [path,old/'supplement'/path.relative_to(u.base),p.old/'supplement'/path.relative_to(u.base),out/'supplement'/path.relative_to(u.base)]):continue
   px=prices(path);arr=[px.get(str(t)[:16],[np.nan]*5) for t in s.times]
   if px.get(str(s.t-M)[:16],[0]*5)[4]<s.q:continue
   buy=a.h.price(arr[0][0],.0025,True,s.tick);sale=a.h.price(arr[w.j][0],.0025,False,s.tick)
   outrows.append(dict(key=w.key,kind=nm,original=w.net,same_exit_net=(sale-buy)*s.q-a.g.fee(s.idx,buy,s.q,True)-a.g.fee(s.idx,sale,s.q,False),symbol=o['trading_symbol']))
 save('strike_sensitivity',outrows)
if stage=='detailed':detailed()

def verify():
 data();after=hashes();write('hashes_after.json',json.dumps(after))
 assert after==json.loads((out/'hashes_before.json').read_text())
 assert len(days)==123 and len(A)==246 and len(G)==18450 and len(read('no_trade_55_day_audit'))==55
 assert base.net.gt(0).sum()==40 and len(base)==68 and len(O.day.unique())==123
 assert len(G[G.BB&G.RSI&G.ST&G.window&G.expiry])==1704
 assert not T.symbol.isna().any() and not ((T['index']=='SENSEX')&(T.day==T.expiry)).any()
 assert (T.signal<=T.entry).all() and (T.entry<T.exit).all() and (T.exit.str[11:]<='15:20:00').all()
 bridge=read('additive_bridge').groupby(['cap','rule']).delta.sum()
 stress=read('execution_stress_results')
 for (cap,rule),t in T.groupby(['cap','rule']):
  q=B[(B.cap==cap)&(B.rule==rule)].iloc[0]
  assert abs(t.net.sum()-q.net)<.001 and abs(b.draw(t.to_dict('records'))-q.dd)<.001
  assert abs(q.ND-q.exND-bridge[cap,rule])<.001
  assert (t.debit<=100000+t.net.cumsum().shift(fill_value=0)).all()
  assert (t.entry>t.exit.shift().fillna('')).all() and t.groupby('day').size().max()<=cap
  assert np.allclose(t.groupby('day').net.sum().reindex(days,fill_value=0),Y[(Y.cap==cap)&(Y.rule==rule)].net)
  st=stress[(stress.cap==cap)&(stress.rule==rule)]
  if len(st)>1:
   assert len(st)==50 and abs(st.query('bp==25 and entry_delay==0 and exit_delay==0').net.iloc[0]-q.net)<.001
  if rule=='H8':
   assert all(t[t.number==1][f].tolist()==base[f].tolist() for f in ['key','net','entry','exit','symbol'])
 for _,z in read('baseline_reconciliation').iterrows():
  h=B[(B.cap==z.cap)&(B.rule==z.rule)].iloc[0];assert abs(z.net-h.net)<.001 and abs(z.dd-h.dd)<.001
 assert len(list(out.glob('miss_*.html')))==15
 write('automated_test_results.txt',f"""PASS | Reconciled original fills and daily P&L against 7.2 and single-entry results before experiments
PASS | 123 dates, 246 instrument sessions, 18,450 completed bars, 1,704 pre-pivot candidates
PASS | 68 original first fills, 40 wins, 55 skipped dates, option coverage on 123 dates
PASS | {len(T)} trade records in {len(B)} portfolios. Positive holding time, chronological exclusivity, entry cap, cash, expiry exclusion and closing cutoff
PASS | Daily sums, MTM drawdowns and additive bridges reconcile for every configuration
PASS | H8 retained original first fills exactly under both caps
PASS | Every full stress grid has 50 cells and reproduces base net
PASS | 15 case files and {len(after)} unchanged tracked Python hashes
No live fill, visual-browser or Pine parity validation.""")
def table(z,cols):
 labels=cols.split()
 return '\n'.join(['| '+' | '.join(labels)+' |','|'+'---|'*len(labels)]+['| '+' | '.join(f'{v:,.2f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in z[labels].values.tolist()])
def report():
 verify()
 write('research_assumptions.md',"""# Reproduction and assumptions

Run kingmaker_phase7_3_directional.py with a fresh data directory and then one stage per process in this order. prep, fetch, build, options, run, opps, audit, stats73, detailed, dash, report. The optional live argument on fetch and options enables historical GETs only. To reproduce offline reuse the supplemental research cache and earlier workspace data. Do not use a prior output directory for a different experiment.

## Information and execution
The eligible days inherit Phase 7.2 full-session and previous-session coverage. June 29 through December 24, 2026 fall inside the requested interval. Local exchange time. Positions use the two-lot contract sizes in the archive, prior volume, exact charges, tick rounding and 25 bp each way. Cash and daily loss budgets update after every fill. The daily budget is ₹7,000 on SENSEX calendar expiries and ₹10,000 otherwise. SENSEX same-day expiry options remain excluded. Entry before 14:45, liquidation by 15:20. A second signal must come strictly after exit. No re-entry after daily stop. T10 has simultaneous priority, then NIFTY. No portfolio sums across accounts. Prices use the next available scheduled minute open after completed bars. Open replicates the archived opening observation with a one-minute wait. Recheck uses the first completed minute on second entries. Stress delays are additional. Gaps, spreads, partial fills, queue priority and latency below one minute cannot be reconstructed. MTM uses minute opens plus realized exits as in Phase 7.2. Exit overshoot can exceed the nominal limit.

## Directional tests
TradeWiseWithEase, Adaptive Bull Ratio Strategy (BE-ABRM, Pine v6, MPL 2.0 reference). No Pine source located or copied. Conceptual implementation only. Mirrored puts are experimental. ST 10/3 uses completed five-minute bars. D1 takes a reversal, D2 and D3 add RSI 50 or 55/45. D4 waits one bar for a favorable body and close relative to the previous close. D5 takes the first such confirmation within 15 bars with maximum favorable close extension 0.25% and adverse close capped at one original ATR. D6 also needs a favorable completed one-minute body. Mem and Tol vary one window or extension at a time. ATR variants replace percent tolerance. Reset on reversal or day change. A trigger is consumed even when the portfolio is busy. D7 allows 0.75% extension and needs trend progress, a counter candle and high/low reclaim within 3–15 bars. PB9, PB20, PBatr, PBlevel, PBhl substitute EMA touch, half ATR retracement, signal extreme reclaim or higher low/lower high. D8–11 filter D1 by EMA20 three-bar slope, rising ADX, efficiency above .35 or expanding relative bandwidth. D12 removes pivot, D13 removes BB and D14 adds a remembered pivot/RSI entry with VIX. D15 equals L1. D16 takes D6 from 10:30. D17 combines D0 and D6 throughout. D18 equals H8. Warmup for supplemental slopes and efficiency starts at the first assessable day. Original core indicators retain their historical warmup.

H0 equals D0. H1 adds low-VIX D6. H2–7 add D6 from 10:00, 10:30, 11:00, 11:30, 12:00 or 13:00. H8 permits D6 only for the second slot while retaining ordinary T10 re-entries. H9 adds D7 and H10 adds D12. L0 skips. L1–4 use D6, D7, D6 plus efficiency above .35 and D6 plus rising five-minute VIX, all below 12. L5 uses one lot. L6–8 are the corresponding two-lot and cap controls. X tests hold D6 constant. X10, X15 and X20 protect 5%, 7.5% and 10%. XBE arms cost protection at 15%, Xatr uses 1.5 times seven-minute option ATR after 15%, Xst leaves trend exit and safety rules, Xtime uses the engine stagnation condition with zero activation and 15 observations. ATR and daily protection remain. Activation columns measure high-based eligibility during exposure, which can differ from actual arming under exit latency. Rule D contribution groups realized exits and does not estimate the causal benefit of removing the rule.

## Diagnostics
One largest ordered close excursion per instrument and date, including the opening print. Efficiency equals absolute displacement divided by total absolute path. Strong requires 0.75% and .20 efficiency, slow requires 0.50%, 90 minutes and .12. Union defines meaningful. Categories use first match in market() including opening, gap continuation, reversal, pullback, compression, range and chop. Only complete dates enter. Trend minutes use 15-minute efficiency at least .35 after warmup. Windows report rolling extrema and the whole session. Capture requires same index, side and positive temporal overlap, irrespective of profit. Indicators on a hindsight trend do not prove that trend was predictable. Blocking uses the side of the middle band. Counts overlap, sole counts do not. Expiry and time are hard restrictions, so no prohibited fills are assigned. J means joint or competing blockers, K means no qualifying trend. See bars.csv for all underlying tests. Signals outside the selected side of the bands are not exhaustively searched.

09:30 references use the nearest eligible series available under KINGMAKER restrictions. Strike, side and time comparisons are separate diagnostics. Additional signal snapshots cover D0, D1 and D6. Potential uses the subsequent high through 15:19, including the peak bar low in adverse movement. Executable diagnostic net uses T10 on an isolated ₹1 lakh opportunity, never a same-day portfolio sum. Strike sensitivity holds the original exit timestamp fixed where adjacent contracts are available. No optimum strike is inferred. Three largest-miss cases cannot show an eligible SENSEX option on prohibited expiry dates. Reference charts with no matching D6 entry are explicitly labeled.

Monthly averages are trade conditioned. Winner and loser gross totals group signed net trades. The additive bridge uses pre-cost wins capped at ₹10,000 plus a separate excess bucket and sequentially substitutes frequency, win rate, winner, loser, tail and costs. Order matters. Market attribution partitions the same trades by index, volatility and regime. Net equals favorable excursion minus giveback within each cell. Do not add this second accounting view to the first. Fees and slippage are already included. Panels with fewer than 20 observations are flagged as sparse. Early and late periods have different lengths.

Development sample only. Paired daily differences vs D0 include flat days. Circular moving blocks of five sessions, 10,000 replicates, seed 730, percentile intervals and centered two-sided tests. Bonferroni includes both caps and duplicate controls. Leave-month-out and exclusions omit realized results without re-sizing. Walk-forward ranks cumulative prior net then evaluates the next month. Earlier study design has already seen these dates. No untouched January–May series identified in the local Upstox archive. No independent test or live deployment.""")
if stage=='verify':verify()

def publish():
 report()
 shortlist=['D0','Open','Recheck','Buffer','D1','D4','D5','D6','D7','D16','L3','H1','H2','H3','H8','H9']
 doc="""# KINGMAKER 7.3 | Where directional recovery helped

**Keep T10 + VIX ≥12 as the control. Test H8 as a second-entry challenger.** H8 leaves the first trade alone. Once that position closes, either the next eligible T10 signal or a remembered SuperTrend continuation can take the single remaining slot. It does nothing on completely idle T10 days. There is no evidence yet that the historical increment will persist.

123 assessable sessions in the June 26–December 25, 2026 request. June and December are partial. All INR figures are net of modeled fees and adverse fills unless labeled. Starting equity ₹100,000 per experiment. Two lots except L5. [Dashboard](dashboard.html) · [Assumptions](research_assumptions.md) · [Checks](automated_test_results.txt)

## Verified historical findings

1. **Why the ₹80,766.38 gap?** The early period earned ₹35,627.26 over 87 sessions and the later one ₹116,393.64 over 36. Trading frequency rose from 43/87 to 25/36, win rate from 51.16% to 72%, average winner from ₹5,875 to ₹8,529. Average losses worsened from ₹4,458 to ₹5,304. Net per session rose from ₹410 to ₹3,233. More signals alone cannot explain this. Late trades captured 47.1% of aggregate MFE against 12.8% earlier. Their mean premium return rose from 3.0% to 14.4%. Entry VIX averaged 15.59 versus 13.64. There is no measured improvement in broker execution because both periods use the same model.

"""+table(read('additive_bridge').query("cap==1 and rule=='D0'"),'term delta')+"""

2. **More directional?** More large sustained moves, yes. Average largest move increased from 0.83% to 1.10% and qualifying frequency from 66.7% to 88.9%. Average path efficiency slipped from .225 to .218 and minute direction changes were similar at 179 and 177. T10 selected more persistent entries, with mean entry efficiency rising from .436 to .621. Its 20% premium hit rate rose from 18/43 to 17/25.

## Retrospective theoretical opportunities

3. **June–October supply.** 116 qualifying index sessions across 61 dates. Both indices can trend together.
4. **Missed.** T10 overlapped 19 of 116 in the right direction. It missed 97 index moves, including all qualifying moves on 42 of the 61 dates. Full sample overlap was 35/180 (19.4%). Of the 145 misses, 53 involved trading the other index and 72 involved no trade. These cannot be added as separate available profits.
5. **The 55 skipped days.** 39 had a qualifying spot trend. Under H3, 39 days had a trade, 18 won, 21 lost and 16 stayed flat. Four reached a substantial ₹5,000 realized net threshold, on July 7, August 17, September 22 and December 7. The skipped-day subtotal was +₹22,607.15. Unrestricted D6 on these same dates lost ₹46,740.93. Counts depend on the chosen rule. See no_trade_55_day_audit.csv and option_premium_opportunities.csv. A rising premium alone is insufficient.
6. **Largest blocker.** Bollinger was the sole failed condition on 3,021 bars including 53 dates with missed moves. Pivot removal introduced 27 winners but 34 losses and cut net by ₹120,949 without re-entry. Removing BB cost ₹27,502 and removing VIX cost ₹48,139. None of the isolated removals improved this portfolio. No valid ranking of foregone profit follows from raw rejection counts.
7. **Late?** Of 35 overlaps, 23 started in the first half, two before the move and ten in the second half. Another six positions closed before the move. Entry timing matters on individual trades but blanket acceleration failed.
8. **Slow trends.** 135 misses met the slow criterion, which overlaps the strong classification. The 15 biggest misses are charted by index. A trade in the other index may already have used the capital.
9. **Rule D.** Ten exits accounted for ₹171,299.78 versus ₹152,020.90 total. Other exits combined lost ₹19,278.88. Five early exits earned ₹75,409.43 and five late ones ₹95,890.35. The rate and size rose, the count stayed equal. Unfiltered two-trade T10 reproduced 15 D exits worth ₹262,211.42. This grouping does not establish what would have happened without D.

## Realistically executable simulations and rejected modifications

10. **Earlier detection.** 21 of 68 baseline first entries had an earlier same-direction ST reversal in that index that day. An earlier flip may later invalidate. Immediate D1 lost ₹71,319 without re-entry.
11. **BE-ABRM.** Concept tests only. Plain tolerance D5 lost ₹11,512. The original Pine source was unavailable. Credit TradeWiseWithEase. No exact TradingView replication.
12. **Memory.** D6 improved over D1 but made −₹2,461 alone without re-entry. Three-bar memory earned ₹14,011, five bars ₹6,606 and ten or fifteen bars −₹2,461. Its strongest use was as a second signal.
13. **Delay.** D4 turned the immediate reversal loss into ₹4,308 and D16 earned ₹46,813 without re-entry. Both lagged T10. Delaying every T10 entry for opening confirmation reduced single-entry profit but improved the two-trade result.
14. **Pullback.** D7 earned ₹29,822 and ₹9,457 under the respective caps. H9 underperformed both T10 references. Changing exits alone on D6 also failed to reach T10. No case for replacing the primary entry.
15. **VIX 10–12.** L3 earned ₹22,618 on 20 single-entry trades, driven by 11.5–12. No L3 observations below 10.5 and fewer than ten in each populated low band. The unfiltered two-trade low-VIX cohorts reproduced −₹17,221 T10 and −₹28,009 P6-R.
16. **Low-VIX risk.** L3 with one re-entry earned ₹27,829 at ₹22,648 DD, but removing its five best trades left −₹25,748. H1 increased DD to ₹55,581 and ₹64,192. H8 had only one below-12 trade. Keep the original VIX gate on first entries.
17. **Displacement.** H8 preserved all original first fills and every original winner above ₹10,000. It replaced nine second trades, three winners totaling ₹7,017 and six losers totaling −₹19,902. The 26 new signals earned ₹70,929 after costs. Incremental fees were ₹2,246, already included. Profitable days rose from 39 to 43. Maximum debit was ₹35,861. H8 added ₹83,359.99 early and ₹453.20 late.
18. **Sustainable increment.** Unknown. The observed ₹83,813.19 improvement shrinks by ₹27,159.61 if October 21 alone is removed. Removing each strategy's five best trades left ₹161,829 for H8 versus ₹82,690 for D0. Ten removed left ₹79,655 versus ₹6,243.
19. **Without re-entry.** H3 led raw profit, but DD increased ₹17,359 and the stressed advantage disappeared. D0 remains the reference. Open earned ₹131,653 at ₹24,080 DD if the ₹25,000 ceiling is binding.
20. **One re-entry.** H8 (also D18) earned ₹286,374.29 at ₹27,092.48 DD. It beats both original targets, still exceeding ₹25,000 DD. Buffer led under that stricter ceiling at ₹169,995 and ₹21,866 DD.
21. **Stress.** H8 stayed positive in 50 scenarios. At 50 bp and one minute each way it earned ₹231,133 versus ₹173,114 for D0. At 100 bp and three minutes each way H8 fell to ₹135,676 with ₹43,335 DD. Daily losses can exceed the stop. Its worst baseline day was −₹10,451. H3 with re-entry reached −₹70,659 under stress.

## Statistical uncertainty

H8 improved 17 dates and worsened nine. A five-session moving-block bootstrap of paired daily differences gave an unadjusted 95% interval of ₹16,587 to ₹162,534 and 0.53% negative replicates. Centered p ≈ .025 became 1 after family adjustment. H3 without re-entry had a −₹31,825 to ₹79,314 interval and 21.16% negative replicates. These are resampling results on examined data. The expanding prior-month leader earned ₹150,903 and ₹231,622 from July through December across the two caps. It cannot demonstrate independent validation.

## Paper-forward recommendations

22. Freeze three separate paper books with at most one re-entry. D0 is the benchmark, H8 tests the directional second slot and P6-R Buffer tests the lower-DD alternative. Record all signal times, eligible strikes, skipped fills, spread, latency, fees, peak exposure and paired daily differences. Do not pool results. For a strict single-entry mandate keep D0.
23. **Unverified.** Independent performance, Pine parity, intraminute order sequencing, realistic depth, opening observation availability, stress beyond modeled ranges, missing adjacent strikes, and stability across volatility regimes. Reserve fresh unseen data before revisiting thresholds. No live deployment.

## Leaderboards

Stress is 50 bp each side plus one minute each way. exND is June–October. ex5 removes the five best trades. Full leaderboards include deployment, loss streaks and day thresholds.
"""
 for cap in [1,2]:
  g=B[(B.cap==cap)&B.rule.isin(shortlist)]
  doc+='\n### '+('Without re-entry' if cap==1 else 'With one re-entry')+'\n\n'+table(g,'rule trades active wins net dd pf exND ND ex5 stress')+'\n\n'+table(g,'rule 2026-06 2026-07 2026-08 2026-09 2026-10 2026-11 2026-12')+'\n'
 write('KINGMAKER_PHASE7_3_FINAL_REPORT.md',doc)
 shutil.copyfile(__file__,out/Path(__file__).name)
 archive=out/'KINGMAKER_PHASE7_3.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as f:
  for path in out.iterdir():
   if path.is_file() and path.suffix in ['.md','.csv','.html','.json','.txt','.py']:f.write(path,path.name)
 with zipfile.ZipFile(archive) as f:assert f.testzip() is None;print(len(f.namelist()),archive.stat().st_size)
if stage=='report':publish()
