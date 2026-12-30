"""Read-only replay of frozen 7.3. Usage: python -B kingmaker_phase7_4_h8.py NEW_DIRECTORY stage"""
import sys,json,hashlib,zipfile,shutil
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from types import SimpleNamespace as NS
out=Path(sys.argv[1]);stage=sys.argv[2];old=Path('data/directional73_20261230_001546')
primary=['T10','H8','H8-A','H8-C','H8-J','G7','G11','C2','C12','Buffer']
six=['2026-'+d for d in '07-03 07-13 07-15 09-15 10-21 10-28'.split()]
def hashes():
 return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for root in [Path('.'),Path('adaptive_paper_v2')] for pat in ['*.py','*.yaml','*.toml','*.json'] for f in root.glob(pat) if f.name!=Path(__file__).name}
def write(n,v):(out/n).write_text(v,encoding='utf8')
if stage=='init':
 out.mkdir();write('before.json',json.dumps(hashes()));write('primary.json',json.dumps(primary))
sys.argv[1:]=[str(old),'library']
import kingmaker_phase7_3_directional as h
from kingmaker_phase7_3_directional import b,p,x,u,k,a,days,M,np,pd
def save(n,v):pd.DataFrame(v).to_csv(out/(n+'.csv'),index=False,float_format='%.8f')
def read(n):return pd.read_csv(out/(n+'.csv'))
def setup():
 global bars,by,events
 h.loadopts();bars=h.bars;by={i:NS(**z) for i,z in bars.to_dict('index').items()}
 events={d:sorted([(m,'D0' not in rr,idx,key,s,rr) for m,idx,key,s,rr in g if rr.intersection(['D0','D6','D7','D5'])],key=lambda z:z[:4]) for d,g in h.groups.items()}
 for key,z in by.items():
  if pd.notna(z.origin):
   ori=by[z.index+' '+z.origin];z.extension=z.sign*(z.close-ori.close)/ori.atr
  else:z.extension=np.nan
 x.b.parents['BE20']=dict(arm=20,lock='cost',pct=50,n=3)
def reconcile():
 setup();t=h.read('complete_trade_ledger');rows=[]
 for cap,rr in [(1,['D0','Open','Buffer','H3']),(2,['D0','Open','Recheck','Buffer','H8'])]:
  for n in rr:
   tt,bad,_=h.sim(n,cap);q=t[(t.rule==n)&(t.cap==cap)]
   assert len(q)==len(tt)
   for c,w in zip(tt,q.to_dict('records')):
    assert all(str(c[f])==str(w[f]) for f in 'day key entry exit symbol quantity buy sell reason net'.split())
   z,_,_=b.metrics(tt,tt,bad);row=h.read('final_strategy_leaderboard').query('rule==@n and cap==@cap').iloc[0]
   assert all(abs(row[j]-z[j])<.001 for j in ['net','dd']+[str(m) for m in q.month.unique()])
   rows.append(dict(rule=n,cap=cap,**z));print(cap,n,z['net'],z['dd'])
 q=t.query("rule=='H8' and cap==2");assert len(q)==112 and q.number.eq(2).sum()==44
 assert q[q.number==1].key.tolist()==t.query("rule=='D0' and cap==1").key.tolist()
 assert round(q[q.number==2].net.sum(),2)==134353.39
 save('baseline_reconciliation',rows)
if stage=='init':reconcile()

def valid(n,s,z,f):
 pnl=f['net'];gap=(s.t-f['exit'])/M;sg=s.sign
 if n.startswith('H8-'):
  j=n[-1];prev=by.get(s.idx+' '+str(s.t-5*M))
  return dict(A=pnl<0,B=pnl>0,C=s.side!=f['side'],D=s.side==f['side'],E=f['reason']=='ATR',F=f['reason']=='SuperTrend',G=gap>=5,H=gap>=10,I=gap>=15,J=z.origin>str(f['exit']),K=True,L=True,M=sg*(z.rsi-50)>5,N=prev and z.adx>prev.adx,O=sg*z.slope>0,P=z.eff>.35 and sg*(z.close-z.open)>0,Q=z.vix>=12,R=z.rising,S=z.age<=3,T=z.extension<=.5)[j]
 if n in ['G1','G2','G3']:return pnl<=[3000,5000,10000][int(n[1])-1]
 if n.startswith('Age'):return z.age<=int(n[3:])
 if n.startswith('Pct'):return z.extension*by[s.idx+' '+z.origin].atr/by[s.idx+' '+z.origin].close*100<=float(n[3:])
 if n.startswith('Atr'):return z.extension<=float(n[3:])
 return True
def secondary(n,m,z,rr):
 if n.startswith('C'):
  j=int(n[1:]);cut=15+30*j if j<=7 else 75
  return 'D6' in rr and m>=cut and (z.vix<12 if j==8 else z.vix>=12 if j==9 else z.eff>.35 and z.sign*z.slope>0 if j==10 else True)
 if n.startswith('L'):
  j=int(n[1:]);return ('D7' if j==3 else 'D5' if j==2 else 'D6') in rr and z.vix<12 and {4:z.atrup,5:z.expand,6:z.eff>.35,7:z.rising}.get(j,True)
 return False
def sim(n,bp=25,e=0,l=0,only=False):
 if n in ['Single','Open','Recheck','H3']:return h.sim({'Single':'D0'}.get(n,n),1 if n in ['Single','H3'] else 2,bp,e,l)
 rows=[];cash=top=100000;bad=miss=streak=0
 for d,g in events.items():
  last=-1;f=None;day=0;down=top-cash
  for m,sec,idx,key,s,rr in g:
   if m<=last:continue
   z=by[key];delay=0;parent='T10';budget=k.limit(d)+day
   if budget<=0:break
   if sec:
    if f:
     if n in ['T10','Buffer'] or 'D6' not in rr or not valid(n,s,z,f):continue
     if n in ['H8-K','H8-L']:
      delay=1;last=m+1
      if s.sign*(h.spot(idx,d)[3 if n=='H8-K' else 0][m]-s.pivot)<=0:continue
     if n in ['G6','G7','G8','G9'] and day>0:budget=min(budget,day*{'G6':.75,'G7':.50,'G8':.25,'G9':1}[n])
     if n in ['G10','G11','G12']:budget=min(budget,{'G10':2000,'G11':3000,'G12':5000}[n])
     parent={'XP6':'P6-R','X15':'XBE','X20':'BE20'}.get(n,'T10')
    elif not secondary(n,m,z,rr):continue
   rate,i,j=(25,0,0) if only and not f else (bp,e,l)
   i+=delay;last=m+i
   size=2
   if n=='Size1' or (n=='Size12' and not f) or (n=='Size21' and f) or (n=='SizeLoss' and streak>=2) or (n.startswith('DD') and down>=int(n[2:])*1000) or (sec and ((f and day>0 and n in ['G4','G5']) or (not f and n in ['C11','L8']))):size=1
   orig=s.q;s.q=orig*size//2
   try:why=u.original(s,i,cash,rate/10000)
   finally:s.q=orig
   if why:bad+=int(why=='cash');miss+=int(bool(f));continue
   if n=='Buffer' or (sec and n=='Xpivot'):
    if not hasattr(s,'inside'):
     s.inside=s.sign*(h.spot(idx,d)[3][m:365]-s.pivot);p.F[key]=dict(atr=z.atr)
    w=p.fill(key,i,'P6-R' if n=='Buffer' else 'T10',rate,j,round(budget,2),8,30)
   else:w=b.execute(key,i,parent,False,999,rate,j,size,round(budget,2))
   assert w['debit']<=cash and w['entry']<w['exit']
   top=max(top,cash+w['path_hi']);cash+=w['net'];day+=w['net'];last=m+w['j']
   row=dict(w,rule=n,number=2 if f else 1,source='directional' if sec else 'ordinary',lots=size,vix=s.vix,day_net=day,free=cash-w['net']-w['debit'],balance=cash,day_overshoot=max(0,-k.limit(d)-day))
   rows.append(row)
   if f or w['reason']=='daily' or (sec and n in ['C12','L10','L1']):break
   f=row
  if f or day:streak=streak+1 if day<0 else 0
 return rows,bad,miss
rules=primary+['Single','Open','Recheck','H3']+['H8-'+j for j in 'ABCDEFGHIJKLMNOPQRST']+[q+str(j) for q,N in [('G',12),('C',13),('L',10)] for j in range(1,N+1)]+('Age1 Age2 Age5 Age10 Age15 Pct0.05 Pct0.1 Pct0.15 Pct0.20 Atr0.25 Atr0.75 Atr1 XP6 X15 X20 Xpivot Size1 Size12 Size21 SizeLoss DD10 DD15 DD20').split()
rules=list(dict.fromkeys(rules))
def run():
 setup();ref=sim('H8')[0];ledger=[];daily=[];board=[];distribution=[]
 for n in rules:
  t,bad,miss=sim(n);z,y,c=b.metrics(t,ref,bad)
  if n in ['H8','T10','Buffer']:
   orig=h.sim('D0' if n=='T10' else n,2)[0];assert [(j['key'],j['net']) for j in t]==[(j['key'],j['net']) for j in orig],n
  cash=100000
  for w in t:
   if 'rule' not in w:
    cash+=w['net'];w.update(rule=n,source='directional' if w.get('secondary') else 'ordinary',lots=2,free=cash-w['net']-w['debit'],balance=cash,day_overshoot=max(0,-k.limit(w['day'])-w['day_net']))
  ledger+=t;active=sum(c>0);pnl=np.array([w['net'] for w in t]);wins=pnl[pnl>0];loss=pnl[pnl<0];ids={w['key']:w for w in t}
  q=dict(rule=n,start=100000,end=100000+z['net'],first=active,active=active,idle=len(days)-active,wins=len(wins),losses=len(loss),win_rate=len(wins)/len(t),profitable=sum(y>0),losing=sum(y<0),daily_rate=sum(y>0)/active,lots=sum(w['lots'] for w in t)/active,avg_debit=np.mean([w['debit'] for w in t]),max_debit=max(w['debit'] for w in t),min_free=min(w['free'] for w in t),active_avg=y[c>0].mean(),mean=y.mean(),median=np.median(y),active_median=np.median(y[c>0]),avg_win=wins.mean(),avg_loss=loss.mean(),streak=b.streak(pnl),stress=sum(w['net'] for w in sim(n,50,1,1)[0]),late=z['net']-z['exND'],ex_six=sum(v for d,v in zip(days,y) if d not in six),dd_change=z['dd']-b.draw(ref),large_retained=sum(w['net']>=10000 and w['key'] in ids and ids[w['key']]['net']>=10000 for w in ref),re_losses=sum(w['number']==2 and w['net']<0 for w in t),**z)
  board.append(q);daily.extend(dict(day=d,rule=n,net=v,trades=num) for d,v,num in zip(days,y,c))
  for cut in [1000,2000,3000,5000,7500,10000,15000,20000,30000,-1000,-3000,-5000,-7000,-10000,0]:
   cnt=sum(y>=cut if cut>0 else y<=cut if cut<0 else c==0);distribution.append(dict(rule=n,threshold=cut,count=cnt,all_rate=cnt/123,active_rate=cnt/active if cut else 0))
  print(n,round(z['net']),round(z['dd']))
 save('complete_daily_pnl',daily);save('complete_trade_ledger',ledger);save('daily_profit_distribution',distribution);save('board',board)
if stage=='run':run()

short=primary+['G12','H8-R','Pct0.1','X20','L7','H8-I','Size21']
def stress():
 setup();rows=[];individual=[];board=read('board').set_index('rule')
 for n in short:
  ref={w['key'] for w in sim(n)[0] if w['number']==2}
  for only in [False,True]:
   for bp in [10,25,50,75,100]:
    for i,j in [(0,0)]+[(i,j) for d in range(1,4) for i,j in [(d,0),(0,d),(d,d)]]:
     t,bad,miss=sim(n,bp,i,j,only);net=sum(z['net'] for z in t);loss=-sum(min(0,z['net']) for z in t);y={z['day']:z['day_net'] for z in t};ids={w['key'] for w in t if w['number']==2}
     rows.append(dict(rule=n,second_only=only,bp=bp,entry=i,exit=j,net=net,dd=b.draw(t),pf=1+net/loss if loss else None,worst=min(y.values()),overshoot=sum(w['day_overshoot'] for w in t),cash=bad,failed_second=miss,lost=len(ref-ids),added=len(ids-ref),retained=net/board.at[n,'net']))
     if n in ['T10','H8']:individual.extend(dict(rule=n,second_only=only,bp=bp,entry=i,exit=j,day=d,net=y.get(d,0)) for d in days)
  print(n)
 v=pd.DataFrame(rows);keys=['second_only','bp','entry','exit'];v=v.merge(v[v.rule=='T10'][keys+['net']].rename(columns={'net':'T10'}),on=keys);v['edge']=v.net-v.T10
 save('execution_stress_results',v);save('stress_days',individual)
if stage=='stress':stress()

def data():
 global T,Y,H,R,D,B,A
 T=read('complete_trade_ledger');Y=read('complete_daily_pnl').pivot(index='day',columns='rule',values='net')
 H=T[T.rule=='H8'];R=H[H.number==2];D=T[T.rule=='T10'];B=read('board').set_index('rule');A=h.read('all_session_directional_analysis')
def summarize(z):
 y=z.net;w=y[y>0];l=y[y<0]
 return dict(count=len(z),wins=len(w),losses=len(l),rate=len(w)/len(z) if len(z) else None,profit=w.sum(),loss=l.sum(),net=y.sum(),avg=y.mean(),median=y.median(),avg_win=w.mean(),avg_loss=l.mean(),pf=-w.sum()/l.sum() if len(l) else None,max=y.max(),min=y.min(),dd=b.draw(z.to_dict('records')),consecutive=b.streak(y.values),costs=z.fees.sum()+z.slip.sum(),vix=z.vix.mean(),duration=z.duration.mean(),breaches=(z.day_overshoot>0).sum(),recovered=((z.first_net<0)&(z.day_net>0)).sum(),lost=((z.first_net>0)&(z.day_net<0)).sum(),exit_mix=str(z.first_reason.value_counts().to_dict()),increment=z.delta.sum())
def group(z,col,labels=None):
 return [dict(group=col,bucket=v,**summarize(z[z[col]==v])) for v in (labels if labels is not None else z[col].unique())]
def forensic():
 setup();data();re=[];eff=[];minutes=[];equity=[];sessions=[];opps=[]
 for _,w in H.iterrows():
  s=x.lookup['C',w.key];i,j=w.i,w.j;z=by[w.key];d=w.day
  ht=i+np.argmax(s.high[i:j]);post=s.open[j:];best=post.max();sg=s.sign;under=h.spot(s.idx,d)[3]
  net=lambda v:(lambda sell:sell*w.quantity-w.debit-a.g.fee(s.idx,sell,w.quantity,False))(a.h.price(v,.0025,False,s.tick))
  r=dict(w);r.update(duration=j-i,time_peak=ht-i,peak_to_exit=j-ht,post_best=net(best),post_final=net(post[-1]),post_low=net(post.min()),capture=w.net/w.MFE if w.MFE>0 else None,kind='first' if w.number==1 else w.source)
  for cut in [1000,2000,3000,5000,7500,10000]:r['loss_after_'+str(cut)]=w.net<0 and w.MFE>=cut
  for cut in [1000,2000,3000,5000,7000]:r['win_after_'+str(cut)]=w.net>0 and w.MAE<=-cut
  eff.append(r)
  if w.number==1:
   eligible=[key for m,sec,idx,key,ss,rr in events[d] if (not sec or 'D6' in rr) and ss.t>pd.Timestamp(w.exit) and w.reason!='daily' and w.net>-k.limit(d)]
   opps.append(dict(day=d,after='win' if w.net>0 else 'loss',signals=len(eligible),eligible=bool(eligible)))
   continue
  f=H[(H.day==d)&(H.number==1)].iloc[0];orig=D[(D.day==d)&(D.number==2)];same=bool(len(orig) and orig.key.iloc[0]==w.key)
  code=('D' if 'D6' in z.rules.split() else 'A') if same else ('C' if len(orig) else 'B') if w.source=='directional' else 'E'
  start=s.start;path=sg*(under[:start]-s.pivot);move=sg*(under[start-1:start+j]-s.spot)
  v=b.vol(s.t);ori=by.get(s.idx+' '+str(z.origin));m0=ori.minute if ori else start;seq=sg*(under[m0-1:start]-under[m0-1])
  age=start-m0 if ori else np.nan;g=bars[(bars.day==d)&(bars['index']==s.idx)&(bars.minute>=m0)&(bars.minute<=start)]
  first=x.lookup['C',f.key];fpath=first.sign*(h.spot(first.idx,d)[3][first.start:first.start+f.j]-first.pivot)
  if w.source=='directional':
   assert ori and age<=75 and min(seq[::5])>=-ori.atr-.001 and max(seq[::5])<=.0025*ori.close+.001 and g.sign.eq(sg).all()
   assert sg*(z.close-z.open)>0 and sg*(under[start-1]-h.spot(s.idx,d)[0][start-1])>0
  r=dict(r,**{'first_'+n:f[n] for n in 'index side entry exit buy sell reason net symbol'.split()},classification=code,t10_second=orig.net.sum(),t10_day=Y.at[d,'T10'],delta=Y.at[d,'H8']-Y.at[d,'T10'],after='win' if f.net>0 else 'loss',gap=(s.t-pd.Timestamp(f.exit))/M,same_side=f.side==w.side,pair=f.side+'-'+w.side,index_pair=f['index']+'-'+s.idx,same_index=f['index']==s.idx,origin=z.origin,age_minutes=age,age_bars=z.age,pre_exit=bool(ori and ori.time<=f.exit),fresh=bool(ori and ori.time>f.exit),change=seq[-1],fav=seq.max(),adverse=seq.min(),atr_distance=z.extension,adx=z.adx,rsi=z.rsi,atr=z.atr,band=(z.close-z.lower)/(z.upper-z.lower),pivot=z.distance,st_distance=sg*(z.close-z.st_line),ema_slope=z.slope,eff=z.eff,vix_change=v['vix5'],rising=z.rising,breakout=z.orb,failed_pivot=min(fpath)<=0,pivot_recross=bool(((path[:-1]<=0)&(path[1:]>0)).any()),under_points=move[-1],peak_points=move.max(),atr_contradiction=not z.atrup,rsi_contradiction=sg*(z.rsi-50)<0,ema_contradiction=sg*z.slope<0,choppy=z.eff<.25,stale=z.age>3,extended=z.extension>.5,possible_decay=move[-1]>0 and w.net<0,post_recovery=net(best)>0,stop_limited=w.reason=='daily',cash_before=w.free+w.debit,session_cross=bool(ori and ori.day!=d))
  re.append(r)
 q=pd.DataFrame(re);q['pnl_bucket']=pd.cut(q.first_net,[-np.inf,-7000,-5000,-3000,-1000,0,1000,3000,5000,10000,np.inf],right=False)
 q['age_bucket']=pd.cut(q.age_minutes,[-1,5,10,15,20,30,45,60,75,np.inf])
 save('complete_44_reentry_analysis',q);save('exit_efficiency_analysis',eff);save('eligible_opportunities',opps)
 o=pd.DataFrame(opps);summary=pd.DataFrame(group(q,'after'));summary['eligible_days']=summary.bucket.map(o.groupby('after').eligible.sum());summary['eligible_signals']=summary.bucket.map(o.groupby('after').signals.sum())
 save('reentry_after_winner_vs_loser',summary);save('pnl_buckets',group(q,'pnl_bucket',q.pnl_bucket.cat.categories))
 save('same_vs_opposite_direction',[r for col in ['same_side','pair','index_pair','source','classification','fresh'] for r in group(q,col)])
 save('signal_memory_study',group(q[q.source=='directional'],'age_bucket',q.age_bucket.cat.categories))
 save('unsuccessful_reentry_analysis',q[(q.delta<0)|(q.net<0)])
 save('six_exceptional_recovery_days',q[q.day.isin(six)].assign(edge_without=lambda z:Y.H8.sum()-Y.T10.sum()-z.delta))
 save('reentry_summary',[dict(**summarize(q),dd_delta=b.draw(H.to_dict('records'))-b.draw(H[H.number==1].to_dict('records')))])
 for d in days:
  g=H[H.day==d];cash=100000+Y.loc[Y.index<d,'H8'].sum();start=pd.Timestamp(d+' 09:15')
  px=np.full(375,cash);kind=np.full(375,'flat',dtype=object);part=np.zeros(375);free=np.full(375,cash)
  for _,w in g.iterrows():
   s=x.lookup['C',w.key];i,j=s.start+w.i,s.start+w.j
   px[i:j]=cash+s.open[w.i:w.j]*w.quantity-w.debit;px[j:]=w.balance
   free[i:j]=w.free;free[j:]=w.balance;kind[i:j+1]='first' if w.number==1 else w.source;cash=w.balance
  for i in range(375):
   t=start+i*M;vix=b.VI.at[t,'close'];equity.append(dict(time=t,equity=px[i],free=free[i],kind=kind[i],vix=vix))
   if d not in set(q.day):continue
   row=dict(day=d,time=t,vix_close=vix,equity=px[i])
   for idx in u.INDICES:
    row.update({idx+'_'+c:v[i] for c,v in zip('OHLC',h.spot(idx,d))})

   minutes.append(row)
 save('mtm',equity);mt=pd.DataFrame(minutes).set_index('time')
 for _,w in pd.concat([H,D[D.number==2]]).iterrows():
  if w.day not in set(q.day):continue
  s=x.lookup['C',w.key];tag=w.rule+str(w.number)
  for c in ['open','high','low','close']:mt.loc[s.times,tag+'_'+c]=getattr(s,c)
 save('minute_reconstruction',mt.reset_index())
 e=pd.DataFrame(equity);e['dd']=e.equity.cummax()-e.equity
 for _,g in e[e.dd>0].groupby((e.dd==0).cumsum()):
  i=g.index.min()-1;j=g.dd.idxmax();l=g.index.max()+1;v=e.loc[i+1:j];dt=str(e.time[i])[:10];end=str(e.time[j])[:10]
  parts=e.equity.diff().loc[i+1:j].groupby(v.kind).sum()
  sessions.append(dict(start=e.time[i],low=e.time[j],recovery=e.time[l] if l<len(e) else '',days=(e.time[l]-e.time[i]).total_seconds()/86400 if l<len(e) else None,peak=e.equity[i],trough=e.equity[j],dd=e.dd[j],peak_pct=100*e.dd[j]/e.equity[i],initial_pct=e.dd[j]/1000,losses=sum((H.exit>str(e.time[i]))&(H.exit<=str(e.time[j]))&(H.net<0)),vix=v.vix.mean(),min_free=v.free.min(),regimes=' '.join(A[A.day.between(dt,end)].regime.unique()),**parts.to_dict()))
 save('drawdown_episodes',pd.DataFrame(sessions).nlargest(5,'dd'))
if stage=='forensic':forensic()

def statistics():
 data();t=T.copy();rng=np.random.default_rng(740)
 ix=(rng.integers(0,123,(10000,25,1))+np.arange(5)).reshape(10000,-1)[:,:123]%123
 weights=np.array([np.bincount(row,minlength=123) for row in ix]);boot=weights@Y.values
 res=[];walk=[];month=Y.groupby(Y.index.str[:7]).sum();save('monthly_performance',month.reset_index())
 for m in range(1,len(month)):
  train=month.iloc[:m][primary].sum();best=train.idxmax()
  for n in primary:walk.append(dict(rule=n,month=month.index[m],trained=train[n],picked=n==best,test=month.iloc[m][n]))
 save('walk_forward',walk)
 st=read('execution_stress_results');save('stress_summary',st.assign(superior=st.edge>.001).groupby(['rule','second_only']).agg(mean=('net','mean'),worst=('net','min'),min_edge=('edge','min'),best=('net','max'),beat=('superior','sum'),avg_edge=('edge','mean'),max_dd=('dd','max')).reset_index())
 bands=[0,10,10.5,11,11.5,11.75,12,13,15,100]
 t['band']=pd.cut(t.vix,bands,right=False)
 save('vix_bands',t.groupby(['rule','band'],observed=False).net.agg(['size','sum','mean']).reset_index())
 old=H.set_index('key');r=read('complete_44_reentry_analysis');B0=Y.H8;flat=h.read('no_trade_55_day_audit');miss=set(flat[flat.directional].day)
 for j,n in enumerate(Y):
  v=Y[n];g=T[T.rule==n];g2=g[g.number==2];alt=g2.set_index('day')
  rec=B.loc[n].to_dict();rec.update(rule=n,added_days=sum((v!=0)&(B0==0)),added_winning=sum((v>0)&(B0==0)),added_losing=sum((v<0)&(B0==0)),newly_positive=sum((v>0)&(B0<=0)),lost_positive=sum((v<=0)&(B0>0)),missed_traded=sum(v.loc[list(miss)]!=0),missed_pnl=v.loc[list(miss)].sum(),extra_capital=rec['max_debit']-B.at['H8','max_debit'],extra_fees=rec['fees']-B.at['H8','fees'],saved_days=sum((v>0)&(B0<0)),positive_to_loss=sum((g2.day_net<0)&(g2.day_net>g2.net)),replacement=sum(w.source=='directional' and w.day in alt.index and alt.at[w.day,'source']=='ordinary' for w in r.itertuples()),better_months=sum(month[n]>month.H8+.01),AugSep=month[n].iloc[2:4].sum(),recovery_retained=sum(v.loc[six]>0))
  for field in rec:B.loc[n,field]=rec[field]
  paths=np.zeros((123,3))
  for d,z in g.groupby('day'):
   arr=z.net.cumsum()-z.net;paths[days.index(d)]=[max(0,max(arr+z.path_hi)),min(0,min(arr+z.path_lo)),b.draw(z.to_dict('records'))]
  high=np.zeros(10000);net=high.copy();dd=high.copy();a0=v.values
  for row in ix.T:
   hi,lo,local=paths[row].T;dd=np.maximum(dd,np.maximum(local,high-net-lo));high=np.maximum(high,net+hi);net+=a0[row]
  for ref in ['T10','H8']:
   delta=(v-Y[ref]).sum();arr=boot[:,j]-boot[:,Y.columns.get_loc(ref)];lo,hi=np.quantile(arr,[.025,.975]);pv=(1+sum(abs(arr-delta)>=abs(delta)-.00001))/10001
   res.append(dict(rule=n,ref=ref,delta=delta,low=lo,high=hi,mean_low=lo/123,mean_high=hi/123,under=sum(arr<-.001)/10000,p=pv,adjusted=min(1,pv*2*(len(Y.columns)-1)),dd05=np.quantile(dd,.05),dd50=np.median(dd),dd95=np.quantile(dd,.95),top5_share=1-rec['ex5']/rec['net'],ex8jul=v.sum()-v['2026-07-08'],ex21oct=v.sum()-v['2026-10-21'],ex_six=v.drop(six).sum(),**{'omit'+m:v.sum()-val for m,val in month[n].items()},**{'ex'+str(k):rec['ex'+str(k)] for k in [1,3,5,10]}))
 save('statistical_robustness',res)
 board=B.sort_values('net',ascending=False).reset_index(drop=True);save('final_strategy_leaderboard',board)
 for title,pat in [('selective_h8_results','H8|Age|Pct|Atr'),('profitable_day_protection','G|H8$'),('h3_h8_combination_results','C|H8$'),('low_vix_results','L|H8$'),('capital_survival_analysis','Size|DD|H8$'),('exit_tests','X|H8$')]:save(title,board[board.rule.str.match(pat)])
 save('daily_paired',(Y.H8-Y.T10).to_frame('increment').join(Y[['T10','H8']]).reset_index())
if stage=='stats':statistics()

def missed():
 data();g=h.read('bars');g.rules=g.rules.fillna('');a0=h.read('no_trade_55_day_audit');q=a0[a0.directional];z=h.read('option_premium_opportunities');rows=[]
 for _,w in q.iterrows():
  d=w.day;v=A[(A.day==d)&A.meaningful].sort_values('move',ascending=False);first=True
  for _,a1 in v.iterrows():
   idx=a1['index'];side='CE' if a1.direction>0 else 'PE';seq=g[(g.day==d)&(g['index']==idx)&(g.sign==a1.direction)]
   flips=seq[seq.rev];det=seq[seq.rules.str.split().map(lambda v:'D6' in v).astype(bool)]
   option=z[(z.day==d)&(z['index']==idx)&(z.side==side)&z.net.notna()]
   t=T[(T.rule=='C12')&(T.day==d)&(T.number==1)]
   row=dict(day=d,index=idx,largest=first,side=side,move=a1.move,begin=a1.begin,end=a1.end,why=w.reason,flip=next(iter(flips.time),''),detect=next(iter(det.time),''),contracts=' | '.join(option.symbol.unique()),hindsight_pct=option.potential_pct.max(),net=Y.at[d,'C12'])
   if len(seq):
    bar=(det if len(det) else flips if len(flips) else seq).iloc[0]
    row.update(asof=bar.time,vix=bar.vix,adx=bar.adx,atr=bar.atr,rsi=bar.rsi,band=(bar.close-bar.lower)/(bar.upper-bar.lower),pivot_distance=bar.distance,pivot_pass=bar.distance>0)
   if len(t):
    u0=t.iloc[0];row.update(entry=u0.entry,exit=u0.exit,symbol=u0.symbol,mae=u0.MAE,matching=u0['index']==idx and u0.side==side and u0.entry<a1.end and u0.exit>a1.begin)
   rows.append(row);first=False
 r=pd.DataFrame(rows);save('missed_by_index',r);r=r[r.largest].copy()
 for name in ['begin','detect','entry']:
  r[name+'_bucket']=r[name].map(lambda t:sum(str(t)[11:16]>=n for n in ['10:00','10:30','11:30','13:00']) if pd.notna(t) and t else -1)
  print(name,r[name+'_bucket'].value_counts().to_dict())
 print(len(r),r.entry.count(),sum(r.net>0),r.net.sum(),r.matching.sum());save('missed_39_directional_sessions',r)
 z=read('complete_44_reentry_analysis');st=read('stress_days');ss=st[(~st.second_only)&(st.bp==50)&(st.entry==1)&(st.exit==1)].pivot(index='day',columns='rule',values='net')
 z['stress_day']=z.day.map(ss.H8);z['stress_edge']=z.day.map(ss.H8-ss.T10)
 z['edge_without']=Y.H8.sum()-Y.T10.sum()-z.delta
 z['cohort']=np.where(z.day.isin(six),'six',np.where(z.net<0,'unsuccessful','other'))
 save('six_exceptional_recovery_days',z[z.day.isin(six)]);save('unsuccessful_reentry_analysis',z[(z.net<0)|(z.delta<0)])
 save('pre_entry_features',z.groupby(['cohort','source'])['age_minutes vix adx rsi pivot eff rising fresh extended choppy ema_contradiction failed_pivot breakout'.split()].mean().reset_index())
 print(z[z.day.isin(six)][['day','stress_day','stress_edge','breakout','failed_pivot','age_minutes','rising']].to_string(index=False))
 print(read('statistical_robustness').query("ref=='T10' and rule=='H8'").iloc[:,:12].to_string(index=False))
 print(B.loc[['H8','T10','H8-R','L7','C12','Size1','G7','X20'],['ex_six','2026-11','2026-08','2026-09','min_free','minimum']].round(2).to_string())
 print(read('final_strategy_leaderboard').query('dd<25000').head(4)[['rule','net','dd']])
 print(Y.loc[['2026-11-16','2026-11-17'],['H8','G7','G1','G12','X20','H8-R']])
if stage=='miss':missed()

def dashboard():
 data();q=read('complete_44_reentry_analysis');mt=read('minute_reconstruction');bars=h.read('bars');m=read('missed_39_directional_sessions');st=read('stress_days');st=st[(~st.second_only)&(st.bp==50)&(st.entry==1)&(st.exit==1)].pivot(index='day',columns='rule',values='net')
 css="""<meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>7.4 | Re-entry evidence</title><style>body{max-width:1080px;padding:3%;margin:auto;color:#12304a;background:#f4f7fa;font:16px/1.55 system-ui}table,svg{width:100%;background:white;border-radius:8px;font:13px system-ui}th,td{text-align:right;padding:6px}select,input{padding:9px}article,section{margin-top:20px}div{overflow:auto}small{color:#376478}h2{margin:28px 0 6px}</style>"""
 html=css+'<small>KINGMAKER / DEVELOPMENT SAMPLE / 123 SESSIONS</small><h1>What did the second trade add?</h1><p>₹83,813 above T10 · ₹3,812 excluding six recoveries · ₹27,092 maximum MTM drawdown</p><a href="KINGMAKER_PHASE7_4_FINAL_REPORT.md">Report</a> · <a href="complete_44_reentry_analysis.csv">44 trades</a> · <a href="missed_39_directional_sessions.csv">39 skipped sessions</a><p><input id="search" placeholder="Filter strategy"></p><div style="max-height:320px">'+read('final_strategy_leaderboard')['rule net dd active profitable re_losses stress ex_six ex10'.split()].to_html(index=False,float_format=lambda v:f'{v:,.0f}')+'</div>'
 eq=Y[['H8','T10','X20','Pct0.1','H8-R']].cumsum()+100000
 html+=h.panel('Daily equity · ₹',dict(eq))+h.panel('Daily drawdown · ₹',dict(eq-eq.cummax().clip(lower=100000)))
 e=read('mtm').equity;under=e-e.cummax();html+=h.panel('H8 intraday underwater · daily low',{'MTM':under.values.reshape(-1,375).min(axis=1)})
 html+=h.heat('Monthly net ₹',Y[short].groupby(Y.index.str[:7]).sum().T)
 for file,title in [('reentry_after_winner_vs_loser','First result'),('same_vs_opposite_direction','Direction and index'),('signal_memory_study','Signal age · minutes')]:
  g=read(file);html+=h.heat(title,g.set_index('bucket')[['count','wins','net']])
 r=q[q.source=='directional'];html+=h.heat('Directional second trades by VIX',r.groupby(pd.cut(r.vix,[0,12,13,15,50]),observed=True).net.agg(['size','sum','mean']))
 html+=h.panel('39 skipped dates · chronological C12 net ₹',{'C12':m.net})+h.panel('Sorted daily edge · H8 minus T10 ₹',{'edge':(Y.H8-Y.T10).sort_values(ascending=False)})
 s=read('execution_stress_results')
 for mode in [False,True]:
  v=s[(s.second_only==mode)&(s.entry==s.exit)&s.rule.isin(['H8','T10','X20','Pct0.1'])]
  html+=h.heat(('Second only' if mode else 'All fills')+' · bp × symmetric minutes',v.pivot(index=['rule','bp'],columns='entry',values='net'))
 cases=[];notes=[];gains=[]
 for _,w in q.iterrows():
  d=w.day;idx=w['index'];g=mt[mt.day==d];z=bars[(bars.day==d)&(bars['index']==idx)]
  t0=pd.Timestamp(d+' 09:15');pos=lambda t:int((pd.Timestamp(t)-t0)/M)
  markers=[(pos(t),n) for t,n in [(w.first_entry,'1'),(w.first_exit,'X1'),(w.entry,'2'),(w.exit,'X2')]]
  flip=str(w.origin)[11:16] if pd.notna(w.origin) else 'unobserved';j=pos(w.entry);sg=1 if w.side=='CE' else -1
  a1=g[idx+'_C'].values;turn=sg*a1[:j];turntime=g.time.iloc[int(np.argmin(turn))][11:16]
  level=max(sg*a1[:15]);br=np.flatnonzero(sg*a1[15:]>level);brtime=g.time.iloc[15+br[0]][11:16] if len(br) else 'none'
  label=f"{d} · {w.source} · ₹{w.net:,.0f}"
  body=f"""<h2>{label}</h2>First {w.first_index} {w.first_side} {w.first_entry[11:16]}–{w.first_exit[11:16]} exited by {w.first_reason} for ₹{w.first_net:,.2f}. {w.symbol} entered {w.entry[11:16]} and exited {w.exit[11:16]} by {w.reason} for ₹{w.net:,.2f}. H8 ₹{w.day_net:,.2f} versus T10 ₹{w.t10_day:,.2f}.<p>The most adverse pre-entry minute close in the new direction occurred at {turntime} (retrospective). ST flip {flip}, signal age {w.age_minutes:g} min. First same-side 15-minute range break bar {brtime}. At entry, signed R1/S1 distance {w.pivot:.1f}, RSI {w.rsi:.1f}, ADX {w.adx:.1f}, VIX {w.vix:.2f}, five-minute change {w.vix_change:+.2f}. Risk left ₹{w.limit:,.0f}. Underlying moved {w.under_points:+.1f} aligned points by exit versus {w.peak_points:.1f} peak. Post-exit best open mark ₹{w.post_best:,.0f}. At 50 bp and one minute each way H8 finished ₹{st.at[d,'H8']:,.0f} versus T10 ₹{st.at[d,'T10']:,.0f}.</p>"""
  notes.append(body.replace('<h2>','## ').replace('</h2>','\n\n').replace('<p>','\n\n').replace('</p>',''))
  body+=h.panel(idx+' · five-minute candles',dict(ST=z.st_line,R1=z.R,S1=z.S),245,z,[(j/5-1,n) for j,n in markers])+h.panel('First option opens',{'first':g.H81_open},135,markers=markers)+h.panel('Second option opens',{'second':g.H82_open},135,markers=markers)+h.panel('Account · minute marks',{'₹':g.equity},145,markers=markers)+h.panel('VIX',{'VIX':g.vix_close},120)
  cases.append((label,body));write('case_'+d+'.html',css+body)
 write('session_notes.md','\n\n'.join(notes))
 html+='<h2>Session replay · 09:15–15:29</h2>1 and 2 mark entries, X marks exits. <select id="picker">'+''.join(f'<option value="{i}">{n}</option>' for i,(n,_) in enumerate(cases))+'</select>'+''.join(f'<article data-id="{i}">{body}</article>' for i,(n,body) in enumerate(cases))
 write('dashboard.html',html+"""<script>const box=document.querySelector('#search'),pick=document.querySelector('#picker');function redraw(){document.querySelectorAll('article').forEach(a=>a.hidden=a.dataset.id!=pick.value);document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.cells[0].textContent.toLowerCase().includes(box.value.toLowerCase()))}box.oninput=pick.onchange=redraw;redraw()</script>""")
if stage=='dash':dashboard()


def audit():
 data();q=read('complete_44_reentry_analysis');z=read('execution_stress_results')
 assert len(Y)==123 and len(H)==112 and len(q)==44 and q.net.gt(0).sum()==23
 assert (q.delta<0).sum()==9 and not q.session_cross.any()
 assert abs((Y.H8-Y.T10).loc[six].sum()-80001.16)<.01
 assert len(read('missed_39_directional_sessions'))==39
 assert len(read('minute_reconstruction'))==44*375 and len(list(out.glob('case_*.html')))==44
 equity=read('mtm').equity;assert abs((equity.cummax()-equity).max()-27092.48)<.001
 assert np.allclose(equity.values.reshape(-1,375)[:,-1],Y.H8.cumsum()+100000)
 assert len(z)==len(short)*100
 for n,g in T.groupby('rule'):
  assert (g.entry>g.exit.shift().fillna('')).all() and (g.entry<g.exit).all() and (g.exit.str[11:]<='15:20:00').all()
  assert not ((g['index']=='SENSEX')&(g.expiry==g.day)).any()
  assert g.free.min()>=0 and g.groupby('day').size().max()<=2
  assert np.allclose(g.groupby('day').net.sum().reindex(days,fill_value=0),Y[n])
  assert abs(g.net.sum()-B.at[n,'net'])<.001 and abs(b.draw(g.to_dict('records'))-B.at[n,'dd'])<.001
  if n in short:assert np.allclose(z[(z.rule==n)&(z.bp==25)&(z.entry==0)&(z.exit==0)].net,g.net.sum())
  if n.startswith(('H8','G','Age','Pct','Atr','X')):assert g[g.number==1].net.tolist()==H[H.number==1].net.tolist()
 hs=hashes();assert hs==json.loads((out/'before.json').read_text());write('after.json',json.dumps(hs))
 write('automated_test_results.txt',f"""PASS · Nine baselines on archived fills, exit reasons, monthly totals and drawdowns.
PASS · 112 H8 trades. 68 original first fills and 44 re-entries. 23 second winners. Six-date recovery and nine deteriorations.
PASS · Directional signal origins, age, signed extension, trend continuity and completed confirmation checks in forensic stage.
PASS · {len(Y.columns)} books and {len(T)} simulated records. Chronological order, two-trade cap, expiry block, available cash, closing cutoff, daily totals and MTM drawdown.
PASS · First trade unchanged under directional filters, protection and exit tests.
PASS · 123 MTM closing balances, max DD, 39 skipped dates, 44 minute case histories and 44 charts.
PASS · {len(z)} stress runs including base case reproduction for both scopes.
PASS · {len(hs)} tracked files unchanged. Research only. Browser rendering and actual fills untested.""")
 print(len(Y.columns),len(T))
if stage=='audit':audit()

if stage=='inspect':
 import inspect
 print(inspect.getsource(p.v.k.calculate_indicators)[:1200])
 print({key:value for key,value in p.v.parent.items() if key in ['rsi_upper','rsi_lower']})


def finish():
 audit();q=read('complete_44_reentry_analysis');v=p.v.k.calculate_indicators.__globals__
 write('h8_exact_strategy_rules.md',f"""# H8 frozen rules

Source kingmaker_phase7_3_directional.py, functions build, loadopts, candidates and sim, plus imported execution routines. The original candidates and hydrated option arrays were reused. Times are local exchange time. Day signals use five-minute candles ending 09:20 to 14:40 in five-minute increments.

1. D0 is the sole first-entry source. The completed underlying close for calls must be above bullish SuperTrend ({v['SUPERTREND_LENGTH']}, {v['SUPERTREND_MULTIPLIER']}), R1 and upper Bollinger band ({v['BOLLINGER_LENGTH']} closes, {v['BOLLINGER_DEVIATIONS']} population standard deviations). Wilder RSI({v['RSI_LENGTH']}) must exceed 55. Puts reverse the conditions with S1, lower band and RSI below 45. Previous-session P is (high + low + close)/3. R1 = 2P − low and S1 = 2P − high. Last completed India VIX minute close must be ≥12.
2. D6 records an intraday SuperTrend (10,3) direction change, flip time, close and Wilder ATR(14). For the next 1–15 completed bars the sign must persist. Every signed five-minute closing displacement since the flip must remain between −1 original ATR and +0.25% of the flip close. Neither intrabar extremes nor the end-of-day regime are used. First qualifying close must advance versus its open and the previous close, with a same-sign final one-minute candle. The first trigger is consumed even if busy. A new reversal replaces it and overnight memory is cleared. D6 has no mandatory VIX, RSI, pivot, BB, ADX, EMA, opening range or opposite-side gate.
3. After the first exit, the earliest strictly later D0 or D6 event wins. A reversal while the first trade is open can qualify later. D0 takes priority at a tie, then NIFTY, then key. There is no intentional H8 delay. A failed fill consumes the timestamp. No trade after a daily stop. One position, maximum two entries, no stacking.
4. Nearest archived eligible expiry and KINGMAKER premium selection using prior close and a 1% spot premium target, with neighboring strikes checked. Same-day SENSEX excluded. Two historical lots, prior-minute volume at least quantity, cash covers debit plus fees. Use the scheduled minute open after confirmation before 14:45 with 25 basis points adverse each side and tick rounding. Additional latency moves the fill and rechecks volume, cash, reversal and cutoff. No guaranteed fill at an intrabar high.
5. T10 protects +10% after +20% option high, effective on following bars. A gap can fill at the opening print, otherwise stop detection uses the next open. Rule D activates at +50% and checks five-minute boundaries for the last three minute highs strictly below the prior peak and closing premium below three minutes earlier. Underlying adverse closing movement of 1.5 signal ATR from the last pre-fill close triggers invalidation. The original trend flip or 15:20 closes remaining exposure. Daily budget is ₹7,000 on SENSEX expiry calendar dates, ₹10,000 otherwise, plus realized daily P&L. Option low crossing the marked budget triggers a next-open exit. Limits can overshoot. No daily upside cap.
""")
 write('research_assumptions.md',"""# Research protocol

Use the original workspace and run kingmaker_phase7_4_h8.py NEW_DIRECTORY STAGE in separate processes with stages init, run, stress, forensic, stats, miss, dash, finish. init refuses an existing directory. The input cache, Phase 7.1–7.3 engines, spot, VIX and option archive are required. No trading endpoint is used. The original code remains frozen.

## Experiments
The initial primary set is in primary.json. Other rules including X20 and Pct0.1 are exploratory. H8 also represents H8-0, G0, C0, L0 and the two-lot sizing control. Filters affect directional second entries only. Later ordinary signals remain eligible. A–F select prior loss, prior gain, opposite, same, ATR or ST exit. G–I require 5/10/15 minutes. J requires a strictly later reversal. K/L check the first post-signal minute close/open against the pivot and wait one minute. M requires RSI 55/45. N uses rising ADX14. O uses aligned three-bar EMA20 slope. P requires 14-bar path efficiency above .35 and aligned body. Q requires VIX ≥12. R requires positive five-minute VIX change. S requires age ≤15 minutes. T limits signed displacement to 0.5 ATR. Age counts bars. Pct and Atr tighten current signed displacement at the frozen D6 trigger. They do not rescan the rest of that reversal.

G1–3 reject directional second trades above ₹3k/5k/10k first profit. G4 equals G5, one lot after a win. G6–9 protect 25/50/75/0 percent of first profit through a tighter shared budget. G10–12 cap directional loss budgets at ₹2k/3k/5k. X15 and X20 replace the directional lock with cost-adjusted breakeven from 15/20 percent. XP6 changes the parent, Xpivot adds a 0.2 ATR adverse pivot close during the first 30 minutes. Rule D otherwise remains. Size12/21 use the indicated lots in first/second order. SizeLoss reduces both after two consecutive losing active days. DD rules evaluate prior MTM peak versus opening cash once daily. One lot throughout is Size1.

C1–7 admit a secondary D6 first signal from 10:00 through 13:00 in 30-minute steps. C8–13 use 10:30. C8/9 split below versus at least 12. C10 requires aligned slope and efficiency above .35. C11 uses one secondary first lot. C12 ends the day after a secondary first entry. C13 repeats C2. Every first opportunity competes chronologically. L rules add a below-12 first option alongside H8 from the start. L1 and L10 use D6 with no subsequent trade after a secondary first. L2 uses D5 without final one-minute confirmation. L3 uses the archived D7 pullback reclaim. L4–7 add rising ATR, expanding relative BB width, efficiency above .35 or five-minute VIX rise. L8 uses one lot for that entry and L9 uses two. No forced low-VIX entry.

## Interpretation
Signal counts after a first exit include all subsequent qualifying timestamps before resolving priority or fills. A is ordinary, B additional, C replacement, D simultaneous ordinary and D6 eligibility and E other differences. A and D both count as ordinary. Re-entry DD is measured on that subledger. Portfolio DD uses minute opens less debit, then net at exit. Equity after sale includes realized fees. Episode contributions sum minute changes through the trough. Current and closing accounts differ from free cash. Excursion and post-exit marks use available bars through 15:20. First maximum high bar timestamps are minute precision. They do not guarantee execution. A favorable underlying move with a losing option can reflect volatility, friction or decay and does not identify theta. Choppy means efficiency under .25, extended means signed distance above .5 ATR and stale means over 15 minutes. Opening range uses the first 15 minutes. Pre-entry extrema and trend labels are descriptive only.

The 39-date table uses the biggest qualifying ordered move per day, with both instruments in missed_by_index. The inherited trend definition uses 0.75% and path efficiency ≥.20, or 0.5%, duration ≥90 minutes and efficiency ≥.12. Detection is first aligned D6 of the day. Indicator snapshot falls back to first aligned flip or bar. Contracts and upside use available Phase 7.3 reference samples. C12 is the independent portfolio alternative. Matching requires same index and side with time overlap. Timing buckets 0 through 4 start at open, 10:00, 10:30, 11:30 and 13:00. −1 indicates absence.

All daily results include idle dates. Rates in CSV are fractions. Daily distribution threshold zero means inactive. Stress varies entry only, exit only and both, plus zero delay, for 10/25/50/75/100 bp. Second-only stress leaves first fills at baseline. Stress in the leaderboard is 50 bp plus one minute each way. No order-book depth or subminute fills inferred. Early is June–October and late November–December. Partial months are retained. Leave-outs remove realized observations without rerunning subsequent capital. Bootstrap uses 10,000 paired circular five-session blocks resampled to 123 days with seed 740, preserving each daily path high, low and local DD. Confidence intervals are empirical percentiles. Centered two-sided p values use Bonferroni over both references and 84 alternatives. The six dates are selected after seeing results. Expanding training chooses highest accumulated net among the initial primary set each month from July. All observations are development data. No unused January–May or older full matching dataset was located in the local Upstox archive. No independent performance estimate is available.
""")
 board=read('final_strategy_leaderboard');stress=read('stress_summary')
 doc="""# KINGMAKER 7.4 | Keep H8 frozen for paper validation

**₹83,813.19 historical advantage over T10. Removing six recovery days leaves ₹3,812.03.** That concentration is the main reason to avoid promoting a tuned variant. No tested rule reached H8 profit at less than ₹25,000 MTM drawdown.

[Dashboard](dashboard.html) · [44 trade records](complete_44_reentry_analysis.csv) · [Individual session notes](session_notes.md) · [Rules](h8_exact_strategy_rules.md) · [Methods](research_assumptions.md)

## Verified historical findings

123 sessions from June 29 through December 24 inside the requested 2026 window. ₹1 lakh starting cash, two lots, modeled charges and 0.25% adverse fills. All nine comparisons reconciled at trade level. H8 ended at ₹386,374.29 with 43 profitable and 25 losing active days, 55 idle dates and 63.24% active-day win rate.

1. **Source of the edge.** All 68 first trades matched. The 17 additional re-entries earned ₹35,555.40. Nine replacements earned ₹35,373.41 in place of −₹12,884.38, adding ₹48,257.79. Second trades directly earned ₹134,353.39 against ₹50,540.20 for T10.
2. **Outcomes.** 23/44 profitable (52.27%). Winners earned ₹199,284.29 and losses totaled ₹64,930.90. PF 3.07, average ₹3,053.49, median ₹1,752.44 and five consecutive losses at worst. Modeled costs including slippage ₹13,184.61. Adding second trades increased DD ₹1,814.43 over first-only.
3. **Sources.** 18 ordinary trades earned ₹63,424.58 with nine wins. 26 directional trades earned ₹70,928.81 with 14 wins. Zero ambiguous dual triggers or other unexplained differences.
4. **Opposite side.** Every directional second trade switched sides. Every ordinary one stayed on the same side. Opposite earned more in total but less per trade (₹2,728 vs ₹3,524). Source and direction cannot be separated. H8-C changes nothing in this sample.
5. **REJECT loss-only.** After first losses, ten of 23 won and earned ₹80,042.60. After wins, 13 of 21 won and earned ₹54,310.79. Eight losing starts turned positive and five winning starts turned negative. H8-A keeps ordinary re-entries but cuts net by ₹12,054.39.
6. **Six recoveries.** All reversed side before satisfying the opposite pivot. Five exited via Rule D and one via lock. Only three showed rising VIX and three were beyond the opening range. Four still closed profitable at 50 bp plus one minute each way. July 13 and October 28 turned negative. All six still beat matched T10 at that stress.

"""+h.table(read('six_exceptional_recovery_days'),'day first_reason age_minutes t10_day day_net delta stress_day edge_without')+"""

7. **Detectability.** The reversal and confirmation were observable, but the favorable outcome was unknown. Mean age was 7.5 minutes versus 12.5 for losing directional entries. ADX averaged 25.4 versus 23.9. Only two of six recrossed the first pivot during the first trade, versus ten of 12 directional losers. This is a post hoc hypothesis. Cross-index trades cannot by themselves establish a genuine reversal.
8. **November.** H8 trailed T10 by ₹3,018.19. On November 16 and 17, profitable CE lock exits were followed by PE losses of ₹6,603.74 and ₹6,191.48 on ATR invalidation. These cost ₹9,514.27 relative to T10 together, partly offset elsewhere. Neither signal was older than ten minutes.

"""+h.table(q[q.delta<0],'day first_net age_minutes reason limit net delta post_best')+"""

## Executable simulated results

9. **INVESTIGATE G7.** Protecting half the first gain on directional re-entry reduced winning-to-losing days from five to three. November 16 and 17 finished +₹2,369 and +₹1,233. Net fell to ₹281,016. DD was ₹25,151. A risk trigger cannot guarantee a floor.
10. **Staleness.** Two entries older than 15 minutes lost ₹1,969 together. The 15-minute age gate reduced total net by ₹1,085 after replacement trades. Five-minute signals earned ₹64,853 but also included failures. Reject a hard age rule on this evidence.
11. **INVESTIGATE tighter extension.** Pct0.1 cut losing re-entries from 21 to 20, retained all six positive recoveries and earned ₹301,333 at ₹25,460 DD. Only four dates changed. G12 retained all six and earned ₹288,334 at ₹25,151 DD. Neither result establishes a stable improvement.

## Retrospective opportunities

12. **Skipped dates.** 26 of 39 largest moves began before 10:00, six before 10:30 in the next interval, two in 10:30–11:30 and five in 11:30–13:00. Aligned D6 appeared on 23 dates. C12 traded 29 dates, 17 profitable and 12 losing for ₹44,891.27. Only seven overlapped the largest move in the same index and direction. The other fills are different opportunities.
13. **INVESTIGATE C12.** It kept regular H8 days eligible and disallowed another trade after a secondary first entry. Net ₹309,110 with 107 active days and 61 profitable. DD rose to ₹36,866. C2 allowing further entries earned ₹262,422 with ₹49,119 DD. Reject both as risk-preserving replacements.
14. **Low VIX.** L7 with rising VIX improved total net by ₹7,538 but DD reached ₹39,388. August improved by ₹110 and September by ₹2,133. Too little evidence for a new low-VIX rule.
15. **Frequency.** Every variant with more than 68 active sessions increased DD. The lowest among them was C9 at ₹30,671.
16. **Capital protection.** H8-R requiring five-minute VIX expansion on directional re-entry led under ₹25,000 DD at ₹272,193 net and ₹20,983 DD. It kept only three of the six recoveries. One lot throughout achieved ₹14,594 DD and ₹147,022 net. H8 minimum closing balance was ₹81,698 and minimum free cash ₹51,150. The largest drawdown ran from November 6 to November 20 and recovered November 25. ₹27,092 was 9.26% of the ₹292,647 peak. Directional entries accounted for ₹15,328 of that decline.

"""+h.table(board[board.rule.isin(short+['Single','Open','Recheck','Size1'])],'rule active trades net dd stress ex_six ex5 ex10')+"""

## Statistical uncertainty and decisions

17. **Execution.** H8 beat matched T10 in 50/50 full scenarios and 50/50 second-only scenarios. Minimum edges were ₹15,412 and ₹26,480. X20 led mean full-grid net at ₹247,723 and returned ₹244,750 at 50 bp plus one minute each way. Pct0.1 had the highest worst case at ₹155,194. Scenarios are correlated sensitivity checks.
18. **Concentration.** C12 retained ₹184,565 after removing its top five winners and ₹102,391 after ten. Its larger drawdown remains. Excluding the six recovery dates H8 earned ₹233,151 versus T10 ₹229,339. The six account for 95.45% of the difference.
19. **Robustness.** Better execution resilience in this replay, unresolved generalization. Paired 95% bootstrap range for H8 minus T10 was ₹15,528–₹1,63,847. Underperformance frequency was 0.63%. Adjusted p reached 1. H8 bootstrap median MTM DD was ₹31,585 with 95th percentile ₹47,548. This resamples the same exceptional events. X20 improvement over H8 ranged from −₹15,395 to +₹46,644. The walk-forward selector used Buffer in July and C12 thereafter. Prior research already examined these months.
20. **PAPER-VALIDATE** three isolated books. T10 provides the control, unchanged H8 tests the second-entry advantage and X20 tests cost breakeven after a 20% directional gain. X20 lowers the locked floor versus T10, allowing more giveback. It also incurred 22 losing re-entries. Keep it experimental. Compare paired daily results, stop overshoots, spread and fill records before changing rules.
21. **Unresolved.** No independent holdout. Limited low-VIX and stale observations, post hoc event selection, missing order-book depth, possible decay versus volatility effects and uncertain intraminute sequencing. Keep H8 frozen. No live recommendation.
"""
 write('KINGMAKER_PHASE7_4_FINAL_REPORT.md',doc)
 shutil.copyfile(__file__,out/Path(__file__).name)
 dest=out/'KINGMAKER_PHASE7_4.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as f:
  for path in out.iterdir():
   if path.is_file() and path!=dest:f.write(path,path.name)
 with zipfile.ZipFile(dest) as f:assert f.testzip() is None;print(len(f.namelist()),dest.stat().st_size)
if stage=='finish':finish()
