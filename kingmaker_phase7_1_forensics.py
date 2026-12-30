"""Phase 7.1. Use a fresh output folder or the current run's folder for staged execution."""
import upstox_six as u
from upstox_six import pd,np,x,a,k,m,r,v,y,M,groupby,base,Path,datetime,sys,quote
from functools import lru_cache
from copy import copy
import hashlib,json,itertools,math,zipfile,shutil
from types import SimpleNamespace as NS
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
old=u.out;vx=base/'india_vix'
codes={'V11':'C2','P3':'C5','T10':'T10','P6-R':'P6-R'}
main=['T10','P6-R']
def save(n,d):pd.DataFrame(d).to_csv(out/(n+'.csv'),index=False,float_format='%.8f')
def read(n):return pd.read_csv(out/(n+'.csv'))
def write(n,s):(out/n).write_text(s,encoding='utf8')
def hashes():
 return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in [Path('.'),Path('adaptive_paper_v2')] for p in folder.glob('*.py') if p.name!=Path(__file__).name}
if not (out/'before.json').exists():write('before.json',json.dumps(hashes(),indent=2))
def init():
 global pool,days,groups,VI,Vdaily
 pool=u.setup();days=a.days;u.audit=[];u.calls=0;x.fill_ok=u.fill
 groups=m.groups={d:[(j,list(gr)) for j,gr in groupby(sorted(pool[d],key=lambda s:(s.t,s.idx)),lambda s:s.start)] for d in days}
 VI=pd.read_csv(vx/'minutes.csv');VI.index=pd.to_datetime(VI.timestamp).dt.tz_localize(None)
 Vdaily=pd.read_csv(vx/'vix_and_pnl.csv').set_index('day')
 assert len(days)==123 and list(Vdaily.index)==days
def prepare(s):
 if not hasattr(s,'sym'):u.hydrate(s)
 return s
def parent(key,i,p,br,sr,l):
 s=x.lookup['C',key];old=copy(s);old.q=2*lot
 z=a.h.order(old,dict(x.b.parents[p],lots=lots),i,0,br,sr,False,'',False)
 k.stop(s,z,cap,0)
 return z
a.parent_trade=parent
@lru_cache(None)
def execute(key,i,p,st,w,bp,delay,size,budget):
 global cap,lot,lots
 s=x.lookup['C',key];cap=budget;lots=size;lot=s.q//2;s.q=lots*lot
 try:
  rate=bp/10000
  z=parent(key,i,p,rate,rate,0)
  sj,aj,atr,U=a.fixed(key,i)
  t,reason=m.decide(z['j'],sj if st else None,aj if a.active(aj,i,w) else None)
  if reason=='parent':reason=z['reason']
  j=min(len(s.times)-1,t+delay)
  a.h.close(z,s,j,reason,False)
  cost=z['cost']+z['entryfee'];path=np.r_[s.open[i:j]*s.q-cost,z['net']]
  hi=s.high[i:j].max();lo=s.low[i:j].min();peak=max(0,k.mark(s,z,hi),z['net'])
  return dict(day=s.day,key=key,index=s.idx,side=s.side,signal=s.t,symbol=s.sym,expiry=s.expiry,entry=s.times[i],exit=s.times[j],i=i,j=j,buy=z['buy'],sell=z['sell'],quantity=s.q,net=z['net'],fees=z['entryfee']+z['exitfee'],slip=(z['buy']-s.open[i]+s.open[j]-z['sell'])*s.q,debit=cost,reason=reason,MFE=peak,MAE=k.mark(s,z,lo),giveback=peak-z['net'],path_hi=max(0,max(path)),path_lo=min(0,min(path)),local_dd=k.draw(path),limit=budget,overshoot=max(0,-budget-z['net']),warn=min(s.volume[i],s.volume[j])<s.q)
 finally:s.q=lot*2
def replay(n,rule='base',bp=25,e=0,l=0,constrained=True):
 sel,st,w,wait,check,p=a.spec[codes[n]]
 rows=[];cash=100000;top=cash;bad=0;streak=0;week=None;wk=0;fails=[]
 for d in days:
  dow=pd.Timestamp(d).isocalendar().week
  if dow!=week:wk=0;week=dow
  pnl=0;last=-1;prior=None
  if rule=='pause' and streak>=2:streak=0;continue
  for j,group in groups[d]:
   if j<=last or (prior and rule=='single'):continue
   budget=k.limit(d)+pnl
   if rule=='daily5':budget=5000+pnl
   if rule=='week15':budget=min(budget,15000+wk+pnl)
   if budget<=0:break
   money=cash if constrained else 1e10
   order=a.priority(group,sel,money,bp/10000)
   if check:order=[s for s in order if a.valid(s.sign,a.observation(s,0,0)[0],s.pivot)]
   if not order:continue
   if rule=='alternate' and len(order)>1 and all(not u.fill(s,wait,money,bp/10000) for s in order):order=order[::-1]
   s=order[0];i=wait
   if rule not in ('base','single','alternate','one','reduce','daily5','week15','pause'):
    i=allow(rule,s,prior)
    if i is None:continue
   last=j+i+e
   i+=e;size=1 if rule=='one' or (rule=='reduce' and top-cash>=20000) else 2
   prepare(s);tmp=copy(s);tmp.q=s.q//2*size
   why=u.original(tmp,i,money,bp/10000)
   if why:
    bad+=int(why=='cash');fails.append((d,s.key,why));continue
   assert not s.gaps,(s.key,s.gaps)
   z=execute(s.key,i,p,st,w,bp,l,size,round(budget,2))
   assert z['debit']<=money
   top=max(top,cash+z['path_hi']);cash+=z['net'];pnl+=z['net']
   rows.append(dict(strategy=n,number=1 if prior is None else 2,day_net=pnl,**z))
   if prior or z['reason']=='daily' or pnl<=-k.limit(d):break
   prior=z;last=s.start+z['j']
  wk+=pnl;streak=streak+1 if pnl<0 else 0
 return rows,bad,fails
def draw(rows):
 net=top=dd=0
 for z in rows:
  dd=max(dd,top-net-z['path_lo'],z['local_dd']);top=max(top,net+z['path_hi']);net+=z['net']
 return dd
def baseline():
 global books
 books={};rr=[];reject=[]
 for label,file in [('single',''),('base','reentry_')]:
  ref=pd.read_csv(old/(file+'trades.csv'));summ=pd.read_csv(old/(file+'summary.csv')).set_index('strategy')
  for n in codes:
   b,bad,fs=replay(n,label);books[n,label]=b
   reject.extend([dict(strategy=n,mode=label,day=d,key=key,why=why) for d,key,why in fs])
   q=ref[ref.strategy==n].reset_index(drop=True)
   assert len(q)==len(b) and abs(draw(b)-summ.loc[n,'dd'])<.01
   for z,orig in zip(b,q.to_dict('records')):
    assert all(str(z[f])==str(orig[f]) for f in ['entry','exit','reason','key','symbol','buy','sell','quantity','net']),(n,z,orig)
    assert abs(z['net']+z['fees']-(z['sell']-z['buy'])*z['quantity'])<.011
    rr.append(dict(mode=label,matched=True,**z))
   print(label,n,len(b),round(sum(z['net'] for z in b),2),draw(b),bad,flush=True)
 save('baseline_reconciliation',rr);save('rejected_signals',reject)
if __name__=='__main__' and 'report' not in sys.argv:
 init();baseline()


original_series=u.series
@lru_cache(600)
def supplemental(p):
 if p.exists():return original_series(p)
 path=out/'supplement'/p.relative_to(base)
 if not path.exists():
  if 'live' not in sys.argv:raise RuntimeError(('missing',p))
  if u.calls>=1600:raise RuntimeError('request budget')
  u.calls+=1;u.grab((0,path,p.name.split('.')[0]))
 return original_series(path)
u.series=supplemental
if 'collect' in sys.argv:
 for d in days:
  for s in pool[d]:prepare(s)
 save('selection',u.audit);sys.exit()


def features():
 global F
 F={}
 VI['ema9']=VI.close.ewm(span=9,adjust=False).mean()
 VI['ema21']=VI.close.ewm(span=21,adjust=False).mean()
 VI['pct']=VI.close.rolling(7500,min_periods=375).rank(pct=True)*100
 VI['slope']=VI.ema9.diff(5)/5
 for j in [5,15,30]:VI['delta'+str(j)]=VI.groupby('day').close.diff(j)
 for idx in u.INDICES:
  f=pd.concat([r.frames[idx,d,5] for d in days]).copy()
  # Include the prior warmup embedded in the original frame when available.
  raw=[]
  for p in sorted((base/idx).glob('spot*gz')):
   for t,o,h,l,c,*_ in sorted(u.cache(p,None)):
    if '09:15'<=t[11:16]<'15:30' and t[:10]!='2026-11-08':raw.append(dict(timestamp=t[:19].replace('T',' '),open=o,high=h,low=l,close=c))
  b=pd.DataFrame(v.k.aggregate_bars(raw,5));b['timestamp']=b.timestamp.astype(str);b['day']=b.timestamp.str[:10]
  b=r.indicators(b).set_index('timestamp');assert np.allclose(b.loc[f.index].atr,f.atr)
  C,H,L=b.close,b.high,b.low
  tr=pd.concat([H-L,(H-C.shift()).abs(),(L-C.shift()).abs()],axis=1).max(axis=1)
  smooth=lambda z:z.ewm(alpha=1/14,adjust=False).mean()
  for key,U,D in [('plus',H.diff(),-L.diff()),('minus',-L.diff(),H.diff())]:b[key]=100*smooth(U.where((U>D)&(U>0),0))/smooth(tr)
  b['adx']=smooth(100*(b.plus-b.minus).abs()/(b.plus+b.minus));b['adx_change']=b.adx.diff()
  b['chop']=100*np.log10(tr.rolling(14).sum()/(H.rolling(14).max()-L.rolling(14).min()))/np.log10(14)
  b['eff']=(C-C.shift(14)).abs()/C.diff().abs().rolling(14).sum()
  b['width']=100*(b.upper-b.lower)/b.mid;b['expanding']=b.width.diff()>0
  b['atr_pct']=100*b.atr/C;b['ema20']=C.ewm(span=20,adjust=False).mean()
  for field in ['width','atr']:b[field+'_rank']=b[field].rolling(750,min_periods=250).rank(pct=True)*100
  for field in ['ema20','ema50','rsi']:b[field+'_slope']=b[field].diff(3)/3
  b['separation']=(b.ema20-b.ema50)/b.atr;b['reversals']=b.dir.diff().ne(0).rolling(14).sum()
  b['htf']=np.sign(C.where(b.index.str[14:16].isin(['00','15','30','45'])).ffill()-C.where(b.index.str[14:16].isin(['00','15','30','45'])).ffill().shift(12))
  daily=b.groupby('day').agg(h=('high','max'),l=('low','min'),c=('close','last')).shift()
  for d in days:
   prev=daily.loc[d];hist=b[b.day==d]
   for s in pool[d]:
    if s.idx!=idx:continue
    j=b.index.get_loc(str(s.t));z=b.iloc[j];sign=s.sign;A=z.atr;R=max(.0001,z.high-z.low)
    P=(prev.h+prev.l+prev.c)/3
    assert abs(s.pivot-(2*P-(prev.l if sign==1 else prev.h)))<1e-5
    past=hist.loc[:str(s.t)];q=sign*(past.close-s.pivot)
    gap=100*(past.open.iloc[0]/prev.c-1);dist=sign*(z.close-s.pivot)
    trend='strong' if z.adx>=25 and z.eff>=.4 else 'choppy' if z.chop>=61.8 or z.reversals>=2 else 'sideways' if z.adx<20 or z.eff<.2 else 'moderate'
    rec=dict(z);rec.update(trend=trend,opening_range=past.head(3).high.max()-past.head(3).low.min() if len(past)>=3 else np.nan,prev_range=prev.h-prev.l,gap=gap,expansion=(past.high.max()-past.low.min())/(prev.h-prev.l),higher_confirm=z.htf==sign,
     pivot=s.pivot,distance=dist,distance_pct=100*dist/s.pivot,breakout=dist/A,body=abs(z.close-z.open)/R,wick=1-abs(z.close-z.open)/R,location=(z.close-z.low)/R,prev_momentum=sign*(C.iloc[j-1]-C.iloc[j-2])/A,run=len(list(itertools.takewhile(lambda x:x>0,(sign*(past.close-past.open)).iloc[::-1]))),band_dist=sign*(z.close-(z.upper if sign==1 else z.lower))/A,ema_dist=sign*(z.close-z.ema20)/A,st_dist=sign*(z.close-z.ST)/A,near_minutes=int((q.iloc[:-1].abs()<=.1*A).sum())*5,failed_attempts=((q.shift()>0)&(q<=0)).sum(),extreme_distance=past.high.max()-z.close if sign==1 else z.close-past.low.min(),next_level_dist=sign*(P+sign*(prev.h-prev.l)-z.close),exhaustion=sign*(z.close-z.ema20)>2.5*A and z.adx_change<0,compression=z.width_rank<=20,vol_expansion=z.width_rank>=80,gap_mode='small' if abs(gap)<.25 else 'continuation' if sign*gap>0 else 'reversal')
    F[s.key]=rec
@lru_cache(None)
def vol(t):
 z=VI.loc[t-M];d=z.day;v0=Vdaily.loc[d];chg=z.delta5
 return dict(vix=z.close,prev_vix=v0.prev_close,vix_open=v0.open,vix_day=z.close-v0.prev_close,vix_intraday=z.close-v0.open,vix5=chg,vix15=z.delta15,vix30=z.delta30,vix9=z.ema9,vix21=z.ema21,vix_slope=z.slope,vix_rank=z.pct,vix_direction='unknown' if pd.isna(chg) else 'rising' if chg>.05 else 'falling' if chg<-.05 else 'stable')
def stats(g):
 p=g.net;w=p[p>0];l=p[p<0];re=g[g.number==2];avg=lambda s:s.mean() if len(s) else 0
 return dict(days=g.day.nunique(),trades=len(g),wins=len(w),losses=len(l),win=100*(p>0).mean(),net=p.sum(),pf=-w.sum()/l.sum() if len(l) else np.nan,expectancy=p.mean(),avg_win=avg(w),avg_loss=avg(l),dd=draw(g.to_dict('records')),reentries=len(re),second_net=re.net.sum(),capture=100*p.sum()/g.MFE.sum() if g.MFE.sum() else np.nan,MFE=g.MFE.mean(),MAE=g.MAE.mean(),failure=g.failed.mean(),vix=g.vix.mean(),adx=g.adx.mean(),giveback=g.giveback.mean(),premium=(g.sell-g.buy).mean(),expiry_net=g.loc[g.dte==0,'net'].sum(),extra25bp=((g.buy+g.sell)*g.quantity*.0025).sum(),avoided=g.avoided.mean(),missed=g.missed.mean())
def grouped(g,cols):
 return [dict(zip(cols,key),**stats(t)) for key,t in g.groupby(cols,observed=True,dropna=False)]
def streak(p):return max([len(list(gr)) for loss,gr in groupby(p<0) if loss]+[0])
def episodes(g):
 eq=peak=100000;rows=[];path=[];current=None;pt=None
 for i,z in enumerate(g.itertuples()):
  s=x.lookup['C',z.key]
  for stamp,value in zip(s.times[z.i:z.j+1],np.r_[s.open[z.i:z.j]*z.quantity-z.debit,z.net]):
   val=eq+value
   if val>=peak:
    if current:current.update(recovery=stamp);rows.append(current);current=None
    peak=val;pt=stamp
   else:
    if current is None:current=dict(start=pt or stamp,peak=peak,trough=peak,first=i)
    if val<current['trough']:current.update(trough=val,end=stamp,last=i)
   path.append((stamp,val,peak-val))
  eq+=z.net
 if current:rows.append(current)
 for z in rows:
  t=g.iloc[z['first']:z['last']+1];dd=z['peak']-z['trough']
  z.update(starting=100000,dd=dd,pct=100*dd/z['peak'],pct_initial=dd/1000,trades=len(t),streak=streak(t.net),vix=t.vix.mean(),regime=t.trend.mode().iloc[0],indices=','.join(t['index'].unique()),first_net=t.loc[t.number==1,'net'].sum(),second_net=t.loc[t.number==2,'net'].sum(),decline_days=(z['end']-z['start']).total_seconds()/86400,recovery_days=(z.get('recovery',pd.NaT)-z['end']).total_seconds()/86400,rejections=0)
 return sorted(rows,key=lambda z:-z['dd']),path


def diagnostics():
 rows=[];audit=[];overlap=[]
 earlier=base.parent/'final_614_20261229_164743_881040'
 kite=pd.read_csv(earlier/'trades.csv');st=pd.read_csv(earlier/'supertrend_implementation_audit.csv')
 st=st[st.frame==5].drop_duplicates(['index','timestamp']).set_index(['index','timestamp'])
 for n in codes:
  for tag in ['single','base']:
   prior=None
   for z in books[n,tag]:
    s=x.lookup['C',z['key']];i,j=z['i'],z['j'];d=s.day
    if tag=='single':
     q=kite[(kite.strategy==n)&(kite.day==d)]
     if len(q):
      q=q.iloc[0];stamp=q.key.split(' ',1)[1]
      overlap.append(dict(strategy=n,day=d,old_signal=q.key,new_signal=s.key,old_symbol=q.symbol,new_symbol=s.sym,old_buy=q.buy,buy=z['buy'],old_sell=q.sell,sell=z['sell'],old_net=q.net,net=z['net'],old_atr=q.atr,atr=F[s.key]['atr'],old_ST=st.at[(s.idx,str(s.t)),'ST'] if (s.idx,str(s.t)) in st.index else None,ST=F[s.key]['ST']))
     continue
    O,H,L,C,_=x.spot['C',d,s.idx];U=C[s.start+i-1];future=s.sign*(C[s.start+i:365]-s.pivot)
    hits=np.flatnonzero(future<=0);back=int(hits[0])+1 if len(hits) else np.nan
    cfg=dict(x.b.parents[codes[n] if n in main else 'C11']);ev=copy(s)
    reason=z['reason']
    if reason=='lock':cfg.pop('arm',None)
    if reason=='D':cfg['pct']=100000
    if reason=='SuperTrend':ev.st=None;ev.b=len(ev.times)-1
    alt=a.h.order(ev,cfg,i,0,.0025,.0025,False,'',False);k.stop(ev,alt,z['limit'],0)
    sj,aj,atr,_=a.fixed(s.key,i)
    stop=m.decide(alt['j'],sj if n not in main and reason!='ST9' else None,aj if reason!='ATR' and a.active(aj,i,a.spec[codes[n]][2]) else None)[0]
    stop=j if reason in ('daily','squareoff') else max(j,stop)
    def mark(t):
     px=a.h.price(s.open[t],.0025,False,s.tick)
     return round(px*s.q-z['debit']-a.g.fee(s.idx,px,s.q,False),2)
    follow={f'follow{t}':s.sign*(C[s.start+i+t-1]-U) for t in [1,3,5,10,15,30]}
    holds={f'hold{t}':mark(min(stop,j+t)) for t in [1,3,5,10,15,30,375]}
    assert abs(mark(j)-z['net'])<.011
    dte=(pd.Timestamp(s.expiry)-pd.Timestamp(d)).days
    f=F[s.key];net=z['net'];delta=mark(stop)-net
    flags=dict(A=back<=5,B=f['adx']<20,C=f['trend'] in ['sideways','choppy'],D=follow['follow5']<-atr,E=f['exhaustion'],F=future[j-i-1]>future[0] and s.open[j]<s.open[i],G=z['MFE']>=2000,H=z['giveback']>=5000,I=mark(stop)>0,J=net+z['slip']>0,K=dte==0)
    tags=[t for t in 'AJGIDECBFHK' if flags[t]] if net<0 else []
    t=s.t;v0=vol(t);prior=prior if z['number']==2 else None
    contract=next(o for o in contracts(s.folder) if o['trading_symbol']==s.sym)
    assert 2*contract['lot_size']==s.q and s.expiry==s.folder.name[-10:]
    row={**z,**f,**vol(z['entry']),**follow,**holds}
    row.update(month=d[:7],weekday=t.strftime('%A'),dte=dte,expiry_kind='weekly' if contract['weekly'] else 'monthly',holding=j-i,signal_vix=v0['vix'],return_inside=back,failed=back<=15,peak_minute=int(s.high[i:j].argmax()),low_minute=int(s.low[i:j].argmin()),avoided=max(0,-delta),missed=max(0,delta),recovered=net<0<mark(stop),primary=(tags or ['M'])[0] if net<0 else '',factors=','.join(tags),prev_reason=prior['reason'] if prior else '',prev_result=('win' if prior['net']>0 else 'loss') if prior else '',transition=prior['side']+'-'+s.side if prior else '',direction=('same' if prior['side']==s.side else 'opposite') if prior else '',same_index=prior['index']==s.idx if prior else None)
    rows.append(row);prior=z
 save('kite_overlap',overlap)
 g=pd.DataFrame(rows)
 g['vix_bucket']=pd.cut(g.vix,[-np.inf,*range(11,18),np.inf],right=False).astype(str)
 g['break_bucket']=pd.cut(g.breakout,[0,.05,.1,.2,.3,.5,.75,1,np.inf],include_lowest=True).astype(str)
 g['time']=pd.cut(g.entry.dt.hour*60+g.entry.dt.minute,[555,570,600,630,660,720,780,840,885],right=False,labels=['09:15','09:30','10:00','10:30','11:00','12:00','13:00','14:00'])
 g['dte_bucket']=g.dte.clip(upper=3)
 g['high_vix']=g.vix>=14
 g['wick_heavy']=g.wick>.5
 g['vix_mix']=np.select([(g.vix<13)&(g.trend=='strong'),(g.vix>=15)&g.trend.isin(['choppy','sideways']), (g.vix<13)&(g.vix_direction=='rising'),(g.vix>=15)&(g.vix_direction=='falling')],['low strong','high sideways','low rising','high falling'],'other')
 save('complete_trade_diagnostics',g);save('losing_trade_root_causes',g[g.net<0])
 ref=pd.read_csv(vx/'reentry_trades_vix.csv')
 assert np.allclose(g.vix,ref.vix_before_entry) and np.allclose(g.signal_vix,ref.vix_before_signal)
 for file,dims in [('vix_regime_analysis',['vix_bucket','vix_direction','vix_mix']),('trend_regime_analysis',['trend','compression','vol_expansion','gap_mode','exhaustion','failed']),('breakout_quality_analysis',['break_bucket','wick_heavy']),('expiry_analysis',['dte_bucket','expiry_kind','weekday']),('time_window_analysis',['time']),('exit_efficiency_analysis',['reason','reason high_vix','reason trend']),('instrument_analysis',['index','index side','month index side','index vix_bucket'])]:
  save(file,[dict(dimension=dim,**z) for dim in dims for z in grouped(g,['strategy']+dim.split())])
 save('reentry_forensics',[dict(dimension=dim,**z) for dim in ['number','prev_result','prev_reason','direction','transition','same_index'] for z in grouped(g if dim=='number' else g[g.number==2],['strategy',dim])])
 months=[];eps=[];paths=[];give=[];imp=[];targets=[]
 for n,t in g.groupby('strategy'):
  e,path=episodes(t);eps.extend([dict(strategy=n,**z) for z in e])
  paths.extend([dict(strategy=n,time=dt,equity=val,underwater=-dd) for dt,val,dd in path])
  assert abs(e[0]['dd']-draw(books[n,'base']))<.01
  second=t[t.number==2].net;one=Vdaily[n];two=Vdaily[n+'_two'];single=pd.DataFrame(books[n,'single'])
  imp.append(dict(strategy=n,net=two.sum(),direct=second.sum(),indirect=two.sum()-one.sum()-second.sum(),saved=((one<0)&(two>0)).sum(),lost=((one>0)&(two<0)).sum(),extra_fees=t.fees.sum()-single.fees.sum(),extra_slip=t.slip.sum()-single.slip.sum(),extra_dd=e[0]['dd']-draw(books[n,'single']),extra_breaches=(t.overshoot>0).sum()-(single.overshoot>0).sum(),**{f'top{j}':second.nlargest(j).sum() for j in [1,3,5]}))
  for threshold in [1000,2000,3000,4000,5000,7000,7500,10000]:
   give.append(dict(strategy=n,threshold=threshold,losers_ever_green=((t.net<0)&(t.MFE>=threshold)).sum(),winners_ever_red=((t.net>0)&(t.MAE<=-threshold)).sum()))
  for cut in [1000,2000,3000,5000,7500,10000,15000,-5000,-7000,-10000]:
   targets.append(dict(strategy=n,cut=cut,count=(two>=cut).sum() if cut>0 else (two<=cut).sum(),sessions=len(two)))
  for month,b in t.groupby('month'):
   q=two[two.index.str.startswith(month)];s=stats(b);ep=episodes(b)[0][0];p=b.net;c=np.r_[0,p.cumsum()]
   months.append(dict(month=month,strategy=n,**s,sessions=len(q),idle=len(q)-s['days'],first=s['days'],gross_profit=p[p>0].sum(),gross_loss=p[p<0].sum(),fees=b.fees.sum(),slippage=b.slip.sum(),rr=-s['avg_win']/s['avg_loss'] if s['avg_loss'] else None,median=p.median(),closed_dd=max(np.maximum.accumulate(c)-c),loss_streak=streak(p),losing_days=streak(q),decline=ep['decline_days'],recovery=ep['recovery_days'],avg_minutes=b.holding.mean(),avg_debit=b.debit.mean(),per_session=q.mean(),daily_stop_pct=100*(b.reason=='daily').mean()))
 for name,data in [('monthly_performance',months),('drawdown_episodes',eps),('equity_path',paths),('profit_giveback_analysis',give),('reentry_impact',imp),('daily_targets',targets)]:save(name,data)
@lru_cache(None)
def contracts(folder):return u.cache(folder/'contracts.json.gz',None)
if 'report' not in sys.argv:
 features();diagnostics()


def quality():
 audit=[]
 def check(label,g):
  bad=(g.high<g[['open','low','close']].max(axis=1))|(g.low>g[['open','high','close']].min(axis=1))|(g.low<=0)
  audit.append(dict(series=label,bars=len(g),duplicates=g.timestamp.duplicated().sum(),ohlc_error=bad.sum(),missing=g[['open','high','low','close']].isna().any(axis=1).sum(),stale_proxy=((g.high==g.low)&(g.close==g.close.shift())).sum(),zero_volume=(g.volume==0).sum() if 'volume' in g else np.nan))
 for idx in u.INDICES:
  df=pd.DataFrame([z[:5] for p in sorted((base/idx).glob('spot*gz')) for z in sorted(u.cache(p,None)) if '09:15'<=z[0][11:16]<'15:30'],columns='timestamp open high low close'.split())
  check(idx,df)
 check('India VIX',VI)
 assert len(VI[VI.day.isin(days)])==375*123 and VI.timestamp.is_unique
 for d in days:
  assert all(t in VI.index for t in pd.date_range(d+' 09:15',periods=375,freq='min'))
 seen=set()
 for d in days:
  for s in pool[d]:
   prepare(s)
   if (d,s.sym) in seen:continue
   seen.add((d,s.sym))
   o=next(o for o in contracts(s.folder) if o['trading_symbol']==s.sym)
   p=s.folder/(quote(o['instrument_key'],safe='')+'.json.gz')
   if not p.exists():p=out/'supplement'/p.relative_to(base)
   g=pd.DataFrame([z[:6] for z in sorted(u.cache(p,None)) if z[0][:10]==d and '09:15'<=z[0][11:16]<'15:30'],columns='timestamp open high low close volume'.split())
   check(d+' '+s.sym,g)
 save('data_quality_audit',audit)
 save('coverage',pd.read_csv(old/'coverage.csv'))
 save('all_selections',u.audit)
 prev=pd.read_csv(base.parent/'final_614_20261229_164743_881040/complete_daily_pnl.csv').set_index('day')
 common=prev.index.intersection(days)
 save('overlap_bridge',[dict(strategy=n,dates=len(common),earlier=prev[n].sum(),removed_dates=-prev.loc[~prev.index.isin(common),n].sum(),common_change=(Vdaily.loc[common,n]-prev.loc[common,n]).sum(),added_dates=Vdaily.loc[~Vdaily.index.isin(common),n].sum(),upstox=Vdaily[n].sum(),reentry=(Vdaily[n+'_two']-Vdaily[n]).sum()) for n in codes])
if 'report' not in sys.argv:quality()


def allow(rule,s,prior):
 f=NS(**F[s.key]);b=NS(**vol(s.t));sign=s.sign
 if rule.startswith('second'):
  if not prior:return 0
  first=x.lookup['C',prior['key']]
  test={'secondWin':prior['net']>0,'secondLoss':prior['net']<0,'secondSame':sign==first.sign,'secondOpp':sign!=first.sign,'secondStrong':f.breakout>F[first.key]['breakout'],'secondVix':b.vix>=13,'secondAdx':f.adx>=20,'secondStop3':prior['net']>-3000,'secondStop5':prior['net']>-5000}
  for n in [5,10,15]:test['secondWait'+str(n)]=(s.t-prior['exit'])>=n*M
  return 0 if test[rule] else None
 if rule=='verify':return 1 if a.valid(sign,a.observation(s,0,0)[0],s.pivot) else None
 if rule=='retest':
  O,H,L,C,_=x.spot['C',s.day,s.idx]
  j=s.start
  return next((i+1 for i in range(5) if sign*((L if sign==1 else H)[j+i]-s.pivot)<=0 and sign*(C[j+i]-s.pivot)>0),None)
 tests={'risingVIX':b.vix5>0,'percentile':b.vix_rank>=50,'risingADX':f.adx_change>0,'DI':sign*(f.plus-f.minus)>0,'chop':f.chop<61.8,'EMA':sign*f.ema20_slope>0,'width':f.expanding}
 for label,values,value in [('VIX',[11,12,13,14,15],b.vix),('ADX',[15,18,20,22,25],f.adx),('break',[5,10,15,20,25],100*f.breakout),('body',[50,60,70],100*f.body)]:
  for j in values:tests[label+str(j)]=value>=j
 return 0 if tests[rule] else None
rules='base single alternate one reduce daily5 week15 pause VIX11 VIX12 VIX13 VIX14 VIX15 risingVIX percentile ADX15 ADX18 ADX20 ADX22 ADX25 risingADX DI chop EMA width break5 break10 break15 break20 break25 body50 body60 body70 verify retest secondWin secondLoss secondSame secondOpp secondStrong secondVix secondAdx secondStop3 secondStop5 secondWait5 secondWait10 secondWait15'.split()
def metrics(b,ref,bad):
 ids=lambda arr:{z['key']:z for z in arr}
 cur,orig=ids(b),ids(ref);removed=[z for key,z in orig.items() if key not in cur]
 gain=sum(max(0,z['net']) for z in b);loss=-sum(min(0,z['net']) for z in b)
 net=gain-loss;dd=draw(b);p=sorted([z['net'] for z in b if z['net']>0],reverse=True)
 t=pd.Series(0.,index=days);cnt=t.copy()
 for z in b:t[z['day']]+=z['net'];cnt[z['day']]+=1
 months=t.groupby(t.index.str[:7]).sum()
 stats=dict(net=net,trades=len(b),reentry=sum(z['number']==2 for z in b),dd=dd,recovery=net/dd if dd else None,worst=t.min(),fees=sum(z['fees'] for z in b),slip=sum(z['slip'] for z in b),overshoot=sum(z['overshoot'] for z in b),pf=gain/loss if loss else np.nan,expectancy=net/len(b) if b else None,cash_rejected=bad,minimum=100000+t.cumsum().min(),removed=len(removed),wins_removed=sum(z['net']>0 for z in removed),losses_removed=sum(z['net']<0 for z in removed),added=len(cur.keys()-orig.keys()),sacrifice=sum(max(0,z['net']) for z in removed),saved=-sum(min(0,z['net']) for z in removed),delta=net-sum(z['net'] for z in ref),exND=months.iloc[:-2].sum(),ex_best_month=net-months.max(),**{'ex'+str(j):net-sum(p[:j]) for j in [1,3,5,10]},**months.to_dict())
 return stats,t.values,cnt.values
def experiments():
 leaderboard=[];stress=[];curves={};counts={};extra=[]
 for n in codes:
  ref=books[n,'base']
  for rule in rules if n in main else ['base','single']:
   b,bad,_=replay(n,rule);z,t,c=metrics(b,ref,bad)
   curves[n+' '+rule]=t;counts[n+' '+rule]=c
   if rule=='alternate':extra+=b
   q=replay(n,rule,50,1,1)[0]
   leaderboard.append(dict(strategy=n,rule=rule,stress=sum(h['net'] for h in q),**z))
  print(n,'filters complete',flush=True)
  if n not in main:continue
  for bp in [10,25,50,75,100]:
   for constrained in [True,False]:
    no_delay=None
    for delay in range(4):
     for mode in (['both'] if not delay else ['entry','exit','both']):
      b,bad,_=replay(n,'base',bp,delay if mode!='exit' else 0,delay if mode!='entry' else 0,constrained)
      z,_,_=metrics(b,ref,bad)
      if not delay:no_delay=z['net']
      stress.append(dict(strategy=n,bp=bp,delay=delay,mode=mode,constrained=constrained,delay_cost=no_delay-z['net'],second_change=z['reentry']-sum(q['number']==2 for q in ref),**z))
   print(n,bp,flush=True)
  save('execution_stress_results',stress)
 save('alternate_index_trades',extra)
 L=pd.DataFrame(leaderboard);save('improvement_leaderboard',L);save('capital_survival_analysis',L[L.rule.isin(rules[:8])])
 for name,data in [('complete_daily_pnl_comparison',curves),('daily_counts',counts)]:save(name,pd.DataFrame(data,index=days).rename_axis('day').reset_index())
if 'report' not in sys.argv:experiments()


def validation():
 L=read('improvement_leaderboard');daily=read('complete_daily_pnl_comparison').set_index('day');counts=read('daily_counts').set_index('day')
 months=list(daily.index.str[:7].unique());rng=np.random.default_rng(7101);boot=[];walk=[];rec=[];loo=[]
 N=len(daily)
 for n in main:
  B=L[(L.strategy==n)&(L.rule=='base')].iloc[0]
  part=L[L.strategy==n];ref=daily[n+' base']
  cols=[n+' '+r for r in part.rule if r not in ['base','single','alternate']]
  for month in months[2:]:
   before=daily.index.str[:7]<month;test=daily.index.str[:7]==month
   for style,train in [('expanding',before),('rolling',before&(daily.index.str[:7]>=months[months.index(month)-2]))]:
    for choice in [daily.loc[train,cols].sum().idxmax(),n+' base']:
     walk.append(dict(strategy=n,month=month,window=style,choice=choice,train=daily.loc[train,choice].sum(),test=daily.loc[test,choice].sum(),baseline=ref[test].sum(),increment=(daily.loc[test,choice]-ref[test]).sum()))
  for rule in list(part.rule)+(['P6-R comparison'] if n=='T10' else []):
   key=n+' '+rule if rule!='P6-R comparison' else 'P6-R base'
   p=daily[key];delta=p-ref
   for month in months:
    mask=daily.index.str[:7]!=month
    loo.append(dict(strategy=n,rule=rule,omit=month,net=p[mask].sum(),delta=delta[mask].sum()))
   for block in [1,3,5]:
    ix=(rng.integers(N-block+1,size=(10000,math.ceil(N/block),1))+np.arange(block)).reshape(10000,-1)[:,:N]
    inc=delta.values[ix].sum(1);num=counts[key].values[ix].sum(1)
    exp=p.values[ix].sum(1)/np.maximum(1,num)
    lo,hi=np.percentile(inc,[2.5,97.5]);elo,ehi=np.percentile(exp,[2.5,97.5])
    boot.append(dict(strategy=n,rule=rule,block=block,delta=delta.sum(),low=lo,high=hi,median=np.median(inc),under=(inc<0).mean(),exp_low=elo,exp_high=ehi,adjusted_tail=min(1,(1+sum(inc<=0))/10001*len(cols)*2)))
   if key not in cols:continue
   z=part[part.rule==rule].iloc[0]
   improved=sum(z[h]>B[h] for h in months)
   ok=z.net>=B.net and z.dd<=.75*B.dd and z.exND>0 and z.pf>1.5 and z.stress>0 and z.cash_rejected==0 and z.ex5>0 and improved>=4 and z.trades>=.75*B.trades
   rec.append(dict(strategy=n,rule=rule,improved_months=improved,below30=z.dd<30000,dd_reduction=1-z.dd/B.dd,screen=ok,decision='INVESTIGATE' if ok or (z.delta>0 and z.stress>0) else 'REJECT'))
 save('bootstrap_results',boot);save('walk_forward_results',walk);save('leave_month_out',loo);save('strategy_recommendations',rec)
if 'report' in sys.argv:validation()


def checks():
 import unittest,io,re
 g=read('complete_trade_diagnostics');q=read('baseline_reconciliation');l=read('improvement_leaderboard');b=read('bootstrap_results')
 daily=read('complete_daily_pnl_comparison').set_index('day')
 vix=pd.read_csv(vx/'minutes.csv');vix.index=pd.to_datetime(vix.timestamp).dt.tz_localize(None)
 p=read('equity_path');s=read('execution_stress_results')
 overlap=read('kite_overlap')
 overlap['old_strike']=overlap.old_symbol.str.extract(r'(\d{5})[CP]E$').astype(float)
 overlap['new_strike']=overlap.new_symbol.str.split().str[1].astype(float)
 save('kite_overlap',overlap)
 write('after.json',json.dumps(hashes(),indent=2))
 cases={
 'all_543':len(g)==543 and q.matched.all() and len(q)==918,
 'equity':all(abs(p[p.strategy==n].underwater.min()+l[(l.strategy==n)&(l.rule=='base')].dd.iloc[0])<.01 for n in codes),
 'daily':all(abs(daily[z.strategy+' '+z.rule].sum()-z.net)<.01 for z in l.itertuples()),
 'charges':np.allclose(g.net,(g.sell-g.buy)*g.quantity-g.fees,atol=.011),
 'expiry':(g.dte>=0).all() and not ((g['index']=='SENSEX')&(g.dte==0)).any(),
 'volume':(pd.read_csv(old/'reentry_trades.csv').prior_volume>=g.quantity).all(),
 'entry_order':(g.signal<=g.entry).all() and (g.entry<g.exit).all(),
 'reentry':(g[g.number==2].signal>g.exit.shift()[g.number==2]).all(),
 'cutoff':(g.exit.str[11:]<='15:20:00').all(),
 'stops':not ((g.number==2)&(g.reason.shift()=='daily')).any(),
 'vix_completed':np.allclose(vix.close.loc[pd.to_datetime(g.signal)-M].values,g.signal_vix),
 'warmup':g[['adx','atr','width','rsi','ST']].notna().all().all(),
 'sessions':len(daily)==123 and daily.index.is_unique,
 'two_lots':(g.quantity==np.where(g['index']=='NIFTY',130,40)).all(),
 'stress':len(s)==200 and len(s[s.constrained])==100,
 'stress_parity':all(abs(s[(s.strategy==n)&s.constrained&(s.delay==0)&(s.bp==25)].net.iloc[0]-daily[n+' base'].sum())<.01 for n in main),
 'bootstrap':set(b.block)=={1,3,5} and (b.high>=b.low).all(),
 'capital':all((100000+t.net.cumsum()-t.net>=t.debit-.001).all() for _,t in g.groupby('strategy')),
 'signal_bracket':(read('all_selections').gaps==0).all(),
 'source_preservation':json.loads((out/'before.json').read_text())==hashes()}
 stream=io.StringIO()
 def verify(name):assert cases[name],name
 result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite([unittest.FunctionTestCase(lambda key=name:verify(key),description=name) for name in cases]))
 write('automated_test_results.txt',stream.getvalue());print(stream.getvalue()[-350:])
 assert result.wasSuccessful()
def dashboard():
 import html
 L=read('improvement_leaderboard');g=read('complete_trade_diagnostics');t=g[g.strategy.isin(main)]
 charts=[];r.out=out
 def show(name,title,df,bars=True):
  r.chart(name,title,list(map(str,df.index)),{c:df[c].values for c in df},bars)
  charts.append(name)
 def heat(name,title,df):
  svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 '+str(110+45*len(df))+'" font-family="Arial" fill="#123346"><rect width="100%" height="100%" fill="white"/><text x="20" y="30" font-size="21">'+title+'</text>']
  w=805/len(df.columns)
  for j,c in enumerate(df.columns):svg.append(f'<text x="{140+w*(j+.5)}" y="70" text-anchor="middle">{c}</text>')
  for i,(key,row) in enumerate(df.iterrows()):
   Y=82+45*i;svg.append(f'<text x="10" y="{Y+26}">{key}</text>')
   for j,v0 in enumerate(row):
    color='#c34b35' if v0<0 else '#008977'
    svg.append(f'<rect x="{140+w*j}" y="{Y}" width="{w-3}" height="41" fill="{color}" opacity="{.08+.57*abs(v0)/abs(df.values).max()}"/><text x="{140+w*(j+.5)}" y="{Y+26}" text-anchor="middle">{v0:,.0f}</text>')
  write(name+'.svg',''.join(svg)+'</svg>');charts.append(name)
 months=read('monthly_performance').pivot(index='strategy',columns='month',values='net')
 heat('months','Net by month in INR | June and December partial',months)
 stress=read('execution_stress_results')
 for n in main:
  h=stress[(stress.strategy==n)&stress.constrained&(stress['mode']=='both')].pivot(index='bp',columns='delay',values='net')
  heat(n+'_stress',n+' | INR by slippage (bp per side) and extra minutes on both legs',h)
 for field,title in [('vix','VIX'),('adx','ADX'),('MFE','Favourable excursion'),('MAE','Adverse excursion')]:
  lo=t[field].min();hi=t[field].max();low=t.net.min();high=t.net.max()
  X=lambda q:110+790*(q-lo)/(hi-lo)
  Y=lambda p:340-260*(p-low)/(high-low)
  svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 410" font-family="Arial" fill="#153450"><rect width="100%" height="100%" fill="white"/><text x="20" y="30" font-size="21">{title} and trade net (INR)</text><text x="115" y="59" fill="#176da4">T10</text><text x="210" y="59" fill="#cd511f">P6-R</text>']
  for v0 in np.linspace(lo,hi,6):svg.append(f'<text x="{X(v0)}" y="375" text-anchor="middle">{v0:,.1f}</text>')
  for v0 in [-10000,0,10000,20000,30000]:svg.append(f'<text x="10" y="{Y(v0)}">{v0:,}</text><path d="M100 {Y(v0)} H930" stroke="#ccd7df"/>')
  for n,col in zip(main,['#176da4','#cd511f']):
   for z in t[t.strategy==n].itertuples():svg.append(f'<circle cx="{X(getattr(z,field))}" cy="{Y(z.net)}" r="4" fill="{col}" opacity=".62"><title>{n} {z.day} {z.net}</title></circle>')
  write(field+'.svg',''.join(svg)+'</svg>');charts.append(field)
 for field,what,stat,title in [('vix_bucket','net','mean','Entry VIX bucket | mean INR per trade'),('trend','net','sum','Signal environment | net INR'),('number','net','sum','First and second trades | net INR'),('break_bucket','net','size','Pivot clearance in ATR units | trade count'),('surrender','net','size','Giveback in INR | trade count')]:
  if field=='surrender':t=t.copy();t['surrender']=pd.cut(t.giveback,[-1,1000,3000,5000,10000,np.inf],labels=['0–1k','1–3k','3–5k','5–10k','10k+'])
  d=t.pivot_table(index=field,columns='strategy',values=what,aggfunc=stat,observed=True)
  if 'bucket' in field:d=d.loc[sorted(d.index,key=lambda s:float(s[1:].split(',')[0]))]
  show(field,title,d)
 daily=read('complete_daily_pnl_comparison').set_index('day');p=read('equity_path')
 for key,label in [('equity','Session closing equity in INR'),('underwater','Worst intraday underwater value per session in INR')]:
  d=pd.DataFrame({n:(100000+daily[n+' base'].cumsum() if key=='equity' else p[p.strategy==n].groupby(p.time.str[:10]).underwater.min().reindex(daily.index)) for n in codes})
  d.index=d.index.str[5:];show(key,label,d,False)
 for n in main:
  d=100000+daily[[n+' '+z for z in ['base','VIX12','one','reduce']]].cumsum();d.index=d.index.str[5:];show(n+'_cash',n+' | capital by sizing and filter, INR',d,False)
 body=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Kingmaker 7.1</title><style>body{background:#eef2f4;color:#13364a;font:16px system-ui;margin:4%}main{max-width:1100px;margin:auto}svg{width:100%;margin:12px 0}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:right;padding:8px;border-bottom:1px solid #ddd}input{padding:10px;margin:10px}section{max-height:480px;overflow:auto}th{position:sticky;top:0;background:#123346;color:white}</style><main><h1>KINGMAKER / Phase 7.1</h1><p>123 sessions · Two lots · One re-entry · Net INR after costs · June and December partial</p><p>VIX ≥12 reduced drawdown in both books. Only August and September improved. All thresholds are exploratory.</p><input placeholder="Search strategy or rule" oninput="for(let r of document.querySelectorAll(\'tbody tr\')) r.hidden=!r.innerText.toLowerCase().includes(this.value.toLowerCase())"><section>',L[['strategy','rule','trades','net','dd','pf','stress','exND','ex5']].round(2).to_html(index=False),'</section><p>Stress uses 50 bp plus one minute per leg. exND omits November and December. ex5 removes five largest wins.</p>']
 for name in charts:body.append((out/(name+'.svg')).read_text(encoding='utf8'))
 write('dashboard.html',''.join(body)+'</main>')
if 'publish' in sys.argv:checks();dashboard()


def finish():
 import xml.etree.ElementTree as ET
 g=read('complete_trade_diagnostics');L=read('improvement_leaderboard')
 comp=L[((L.strategy.isin(main))&L.rule.isin(['single','base','VIX12']))|((~L.strategy.isin(main))&(L.rule=='base'))].copy()
 comp['decision']=['KEEP' if n in ('P3','V11') or rule=='single' else 'PAPER-VALIDATE' if n=='T10' else 'INVESTIGATE' if rule=='VIX12' else 'KEEP' for n,rule in zip(comp.strategy,comp.rule)]
 save('comparison',comp)
 save('largest_episodes',read('drawdown_episodes').groupby('strategy').head(5))
 allrows=read('baseline_reconciliation')
 selected=g.drop(columns=['prior_volume','entry_volume','exit_volume'],errors='ignore').merge(pd.read_csv(old/'reentry_trades.csv')[['strategy','key','prior_volume','entry_volume','exit_volume']],on=['strategy','key'],validate='one_to_one')
 recommendations=read('strategy_recommendations')
 recommendations['forward_decision']=recommendations.decision
 recommendations.loc[(recommendations.rule=='VIX12')&(recommendations.strategy=='T10'),'forward_decision']='PAPER-VALIDATE'
 save('strategy_recommendations',recommendations)
 save('complete_trade_diagnostics',selected)
 tables=lambda df,cols:r.table(df,cols)
 write('research_assumptions.md',"""# Scope, methods and audit boundaries

All dates IST. Fixed two lots, independent INR 100,000 accounts. Original entry on completed five-minute RSI 55/45, SuperTrend 10,3, bands 20,2 and R1/S1, S3 priority for V11 and P3, NIFTY priority for T10 and P6-R. P3 observes the underlying open then waits a minute. Eligibility ends before 14:45. Re-entry requires a later signal after exit. Shared daily risk includes realized gains and losses, 7,000 on SENSEX expiry dates and 10,000 otherwise. Daily stop ends activity. Original entry-volume check, tick rounding, Phase 6.13 fees and charge arithmetic. ST9 7,2 with ATR windows 20/15 for V11/P3. Full ATR for T10 and P6-R. T10 arms the 10% lock at 20%, Rule D 50%/3. P6-R arms at 15%, D 40%/5. Next open after completed triggers, existing gap logic, 15:20 cap. No tick reconstruction. Price extremes and volume cannot prove executable liquidity. Daily stops can overshoot.

Signals and pivots use the existing six-month adapter and continuous regular candles. June 12–25 warm-up, November 8 short session omitted and November 9 ineligible. VIX minute history begins June 29. No backfill. Five, fifteen and thirty-minute changes unavailable early in the day stay blank. Signal and entry VIX are last completed minutes. Rank is trailing 7,500 minutes, minimum 375. Slope is five-minute change in EMA9 divided by five. Stable within 0.05 over five minutes. Low below 13, high at least 15 for mixed labels. High VIX in exit breakdown uses 14. No VWAP, futures, Greeks, IV or actual spreads. Holiday and expiry checks use cached exchange contract listings and dates. No independent holiday file, complete chain comparison or independent brokerage statement. Archived Kite ledger comparison uses shared dates, adjusted for different symbols. Source and contract selection effects cannot be uniquely separated.

Signal features use completed five-minute bars. ADX and DI use Wilder smoothing, 14 periods. Trend strong if ADX at least 25 and efficiency at least .40, otherwise choppy if Chop14 at least 61.8 or at least two trend flips in 14 bars, then sideways if ADX below 20 or efficiency below .20, else moderate. Compression and expansion are bottom/top bandwidth quintile over 750 bars. Exhaustion requires signed separation from EMA20 over 2.5 ATR and falling ADX. Gap continuation/reversal compares signal direction to a gap of at least .25%. Higher confirmation compares last completed quarter-hour close to one hour earlier. Next pivot distance uses R2 or S2. Opening range blank until 09:30. Price follow-through and pivot returns after entry are retrospective through square-off even if the actual position exited. Failure means return inside within 15 minutes.

Loss labels are overlapping hypotheses. Primary order A pivot return within five minutes, J execution friction flips sign with frozen fills, G MFE at least 2,000, I positive protected continuation, D adverse five-minute move exceeding ATR, E exhaustion, C choppy/sideways, B ADX under 20, F favourable spot movement with declining premium (decay proxy), H giveback at least 5,000, K expiry exposure, M residual. L denotes capital rejections logged separately. No causal inference. Hold horizons suppress only the triggering mechanism for the trade, retain other protections, daily stop and square-off. Comparisons are frozen-entry, without later trades. Daily stops never overridden. MFE uses candle highs with adverse sale costs. MAE uses lows. Peak times are bar offsets. Loss thresholds are diagnostic. Segment DD concatenates selected trades in time order. Monthly gross profit/loss sum positive/negative net outcomes, fees and slippage already deducted. Full MTM uses minute opens and realized exits per the existing benchmark. Episodes start at a running peak. Contributions use full trades overlapping peak to trough and can differ from the precise MTM change. Durations use elapsed calendar days. No cash rejections on the four two-trade baselines.

Filter names show thresholds. VIX12 applies independently to every signal using completed VIX ≥12. Rising VIX uses positive five-minute change, percentile at least 50. Chop below 61.8, EMA20 slope over three bars, DI direction, rising five-minute bandwidth. verify uses signal-minute opening price beyond pivot and one minute delay. Retest waits up to five completed minutes for pivot touch and close beyond, holds original strike, fills next open. An unavailable confirmation skips the group. Re-entry strong requires greater clearance than first, VIX at least 13 or ADX at least 20 for corresponding tests. Stop3/5 require first loss smaller than threshold. Alternate reverses priority when both are eligible. Single means no re-entry. One means one fixed lot. Reduce uses one lot when realized capital is 20,000 below previous MTM peak. Daily5 and week15 use net loss budgets, ISO week. Pause skips one session after two consecutive red sessions. Positions never overlap. Extra delays follow observation, cap at square-off. Diagnostic unconstrained runs ignore funding only. Stress grid covers originals with re-entry. Variants have primary stress only. No combinations selected.

Removal tests and leave-one-month-out omit fixed contributions. Walk-forward chooses highest prior P&L from individual rule variants over expanding or last two months and scores the next month from chronological standalone books. This is a selection diagnostic, not a dynamically switched funded account. Bootstrap uses 10,000 paired overlapping blocks per length, each resampled to 123 whole sessions. Expectancy divides by resampled trade count. Intervals are percentile estimates. Adjusted tail is a conservative Bonferroni-scaled descriptive bootstrap tail across both strategy families, not a formal significance test. Adjacent thresholds and repeated historical testing increase selection risk. Screen adds analyst conventions of four better months, retaining 75% of trades and positive excluding five best trades. No independent holdout was used. Dashboard filter searches all experiments. Scripts require existing project modules and local data. Run module with a fresh folder and collect live to obtain missing historical candles, then that folder alone, then report publish. No broker orders or live subscriptions.""")
 report="""# KINGMAKER 7.1 | Six-month forensic review

## Decision

Paper-test T10 with a completed India VIX reading of at least 12 alongside unchanged T10 with one possible second trade. Keep P6-R as control. The observed reduction in drawdown merits a test. The threshold is exploratory. No change passed the full screen. All rupee results are modeled, net of trading costs.

"""+tables(comp,'strategy rule trades net dd pf recovery stress exND ex5 decision')+"""

Stress means 0.50% each side plus one minute on both legs. exND excludes November and December, ex5 removes the largest five wins. Single means no re-entry, base allows one. Original P3 and V11 controls here allow one.

## Five weaknesses

1. Concentration. Removing ten largest wins turns T10 to −13,504 and P6-R to −31,783. The filtered books retain only 6,243 and 8,665.
2. First entries in the late summer drawdown. T10 first trades overlapping its worst episode lost 53,811. Second trades added 10,922. Peak 150,460 on August 20 fell to 80,806 on September 24, a 46.3% decline including open profit reversal. Nine consecutive trade losses occurred. Recovery came October 15. P6-R fell from 137,178 to 81,415 over the same dates, recovering November 23. The five largest episodes per strategy are in largest_episodes.csv.
3. Rapid invalidation. Each primary book had 16 losing trades classified as immediate failures costing 58,301. Both choppy groups lost about 28,000–31,000. Retrospective pivot returns alone are not a usable filter.
4. Exit trade-offs. Tight locks can cut long trends. Missing the top of each candle is unavoidable. Cumulative modeled peak-to-exit differences were 670,829 for T10 and 617,483 for P6-R including losing positions. These are not attainable savings.
5. Execution and selection fragility. Some changes that look beneficial entirely depend on a handful of entries or months. Ignoring execution timing or cash restrictions would misstate risk.

## What changed each month?

"""+tables(read('monthly_performance').query("strategy in ['T10','P6-R']"),'strategy month sessions days first reentries net per_session dd failure adx vix')+"""

* June had only June 29–30. Daily VIX closes 13.61 and 13.60 conceal ranges of 12.92–14.07 and 12.91–13.97. June 30's NIFTY puts lost 6,677 on ATR and 3,774 on the daily stop. Two sessions cannot establish a June regime.
* July 8 contributed 39,563 to T10, leaving about −758 for the rest of July. Its 24,400 PE second entry at VIX 12.23 earned 36,362. P6-R kept 35,888 on that entry. The July result depends heavily on this move despite low average VIX.
* August had 45% T10 and 39% P6-R pivot returns within fifteen minutes. T10 first trades lost 16,851 but second trades recovered 15,946. The August 4 NIFTY second trade made 13,412 on Rule D versus 2,915 on P6-R's lock.
* September T10 ATR exits lost 42,344, P6-R 52,779. Only 25% of trades returned inside quickly. ADX averages near 27 did not ensure follow-through. September 24's second put recovered 12,516 for T10 versus 2,999 for P6-R.
* October T10 first trades earned 17,377 versus −8,713 for P6-R. On October 15 T10 held the 22,600 CE for 14,514. P6-R locked 2,356 then earned 8,911 on a second call.
* November T10 earned 64,049 on first entries and 16,354 on seconds, including 17,990 on the November 25 SENSEX call. Stronger directional follow-through and smaller ATR losses helped. Higher VIX alone cannot identify the winners.
* December was partial. T10 first trades made 52,345, seconds lost 1,157. On December 22 the first SENSEX put made 25,406 versus 3,565 for P6-R, which subsequently added 15,373 on NIFTY.

## Volatility, direction and timing

T10's 35 entries below VIX 12 lost 17,221, P6-R's 42 lost 28,009. Rising VIX alone produced 151,921 and 85,947 respectively. Low volatility sometimes accompanied large moves. Strong trend trades earned 121,191 and 153,680. Sideways labels also earned 84,717 and 59,923. Neither label establishes the dominant cause. ADX ≥20 cut totals to 92,657 and 90,738. DI, EMA slope and increasing bandwidth added no consistent value. Inspect choppy signals, 13:00–14:00 losses of 9,950 and 18,953, and low VIX in forward data. Do not blacklist them using these outcomes.

T10 had 42 of 129 breakouts return inside in 15 minutes, P6-R 43 of 148. Among losers with a return before square-off the medians were 15 and 11 minutes. The five smallest clearances earned 35,335 and 22,017. Between 0.50–0.75 ATR both lost about 15,000–17,000. Wick-heavy trades had higher sample expectancy. Evidence conflicts with a blanket weak-breakout ban. Pivot revalidation and a one-minute wait increased T10 to 211,546 with 64,097 drawdown. Timing and revalidation both changed. Retest cut it to 40,986 on 40 trades. Some entries were early, while waiting often missed the move.

NIFTY generated 135,530 for T10 and 98,983 for P6-R with re-entry. SENSEX generated 47,284 and 39,052. Reversing simultaneous priority produced 196,908 and 176,184. A small number of simultaneous opportunities changes later eligibility. Evidence is insufficient for separate index thresholds. Zero-DTE trades were positive in both books. Missing implied volatility and Greeks prevent a reliable decay attribution.

## Exit and re-entry evidence

"""+tables(read('exit_efficiency_analysis').query("dimension=='reason' and strategy in ['T10','P6-R']"),'strategy reason trades net win capture giveback avoided missed')+"""

Avoided and missed are average differences versus protected continuation. ATR protected more than it missed in both books, while locks missed more by that measure. No conclusion about removing locks follows without full replay. Sixteen T10 losses and nine P6-R losses saw at least 3,000 positive excursion. Fifteen and fourteen winners also endured at least 3,000 adverse excursion. Tighter stops risk cutting winners.

T10 second trades were 17 wins and 18 losses, with average gains 8,016 against losses of 3,186. Their 78,931 incremental profit included 42,256 following wins and 36,675 following losses. Seven red sessions turned green and three green turned red. The top five contributed 91,807. P6-R's top five contributed 91,036 versus 58,291 total. T10 wins-only re-entry earned 146,139 and losses-only 140,557. Retain one fresh opportunity following either outcome for paper comparison, always subject to the shared stop. No evidence supports unlimited entries.

## Robustness

"""+tables(L[L.rule.str.startswith('VIX')],'strategy rule trades net dd stress exND ex10')+"""

The VIX12 filter lost some July profit and improved only August and September. October through December were unchanged. T10 removed 35 entries including 13 winners and added one. P6-R removed 42 including 16 winners and added two. T10 drawdown fell 58.4% and P6-R 46.2%. T10's adjacent threshold of 11 left drawdown at 63,601. Threshold 13 kept the drawdown but reduced profit to 178,777. No stable optimum is established.

All 200 reference stress cases stayed positive. Worst constrained T10 net was 94,648 and P6-R 10,878. No break-even boundary observed. P6-R had two cash refusals at 100 bp with two minutes exit-only delay. The effects are nonmonotone because altered entries and locks change later eligibility.

Three-day paired block intervals for incremental VIX12 P&L were −24,446 to 69,466 for T10 and −663 to 90,742 for P6-R. Underperformance frequencies were 19.08% and 2.74%. T10's 44,779 lead over P6-R has interval −25,839 to 118,124. No established superiority. Picking the prior highest profit rule each month under expanding windows changed subsequent net by +3,173 and −51,482. Rolling two-month selection lost 62,354 and 139,995 relative to unchanged rules. Reject routine monthly switching.

## Historical data and decision limits

"""+tables(read('overlap_bridge'),'strategy dates earlier removed_dates common_change added_dates upstox reentry')+"""

All 375 single and 543 two-trade-policy ledger rows reconciled. The earlier 26-session archive shares 24 dates. The bridge isolates sample composition from matched-date movement. On 17 paired active dates T10 changed strike five times, buy 13 times and sell 16 times despite matching signal times. A November 5 option expiry changed from monthly to November 9. Cross-feed differences, warm-up and contract availability remain confounded. The audit found no duplicate or invalid OHLC rows in the inspected slice. It flagged 434 zero-volume option bars and 2,964 repeated flat price observations across inspected series. These are warnings, not proof of stale fills. See research_assumptions.md for exact coverage and method.

Paper validation requires fresh observations through adverse months, measured bid/ask depth, synchronized signal and receipt times, observed latency, independent fee checks and capital controls. The archive was already examined. Keep production unchanged."""
 write('KINGMAKER_PHASE7_1_FINAL_REPORT.md',report)
 for p in out.glob('*.svg'):ET.parse(p)
 shutil.copyfile(__file__,out/Path(__file__).name)
 assert hashes()==json.loads((out/'before.json').read_text())
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file():z.write(p,p.relative_to(out))
 with zipfile.ZipFile(str(out)+'.zip') as z:assert z.testzip() is None;print('Verified',len(z.namelist()))
if 'publish' in sys.argv:finish()

