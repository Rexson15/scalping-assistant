"""Phase 6.12 offline, run from repository root."""
import kingmaker_phase6_11_reversal_research as r
from kingmaker_phase6_11_reversal_research import ag,x,y,k,h,g,v,np,pd,Path,sys,json,sha,datetime,M,itertools,lru_cache,root,day,save,read,write,table,chart
prior=root/'reversal_611_20261228_214440_095072'
addon=root/'agpro_611_20261228_213628_551157'
request=Path(r"C:\Users\rexso\.codex\attachments\742f8999-3fc5-4b4e-ae4a-65011e67215c\Pasted text.txt")
factor=['C11','C11 ATR','C11 ST9','C11 ST9 ATR','S3','S3 ATR','V0','V1']
spec={n:(i//4,bool(i&2),'V1' if i%2 else 'V0','C11') for i,n in enumerate(factor)}
for prefix,N in [('V',15),('A',8),('C',9),('D',4)]:
 for i in range(1,N+1):
  name=prefix+str(i);spec[name]=(1,True,name,'C11')
for i in (1,2,3):spec['P'+str(i)]=(1,True,['V0','V1','V10'][i-1],'C11')
for n in ['T10','P6-R']:
 for u in ['', ' ATR']:spec[n+u]=(0,False,'V1' if u else 'V0',n)
spec['Sensex first']=(2,True,'V0','C11')
spec['Sensex first ATR']=(2,True,'V1','C11')
for i in [2,3,4]:spec['AG'+str(i)]=(1,True,'AG'+str(i),'C11')
def freeze():
 cfg=json.loads((prior/'research_configuration.json').read_text(encoding='utf8'))
 paths=set(map(Path,cfg['hashes']))|set(Path('.').glob('kingmaker_phase6_11*.py'))|set(prior.glob('*.csv'))|set(addon.glob('*.csv'))
 out=root/('hybrid_612_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
 r.out=out
 write('research_configuration.json',json.dumps(dict(request=request.read_text(encoding='utf-8-sig'),hashes={str(p):sha(p) for p in paths},spec=spec,
 decisions="""Fixed Phase 6.11 signal ATR even for delayed fills. Prior completed minute close U. Time limits inclusive. Gain gates use prior completed highs and act next bar. C3 simultaneous cross, C5 two adverse bodies. P1-3 recheck signal-minute open, then fill next minute plus scenario lag, approximate. First confirmed trigger wins, existing exits then ST9 then ATR for ties. Shortlist by highest normal net per family then lowest DD then ID. Stress all. Bootstrap comparison rows and ATR range. No retuning."""),
 ensure_ascii=False,indent=2))
 write('registry.sha256',sha(out/'research_configuration.json'));print(out)
if __name__=='__main__' and '--freeze' in sys.argv:freeze();sys.exit()
def limits(u):
 n=int(u[1:]) if u.startswith('V') else 0
 return {8:5,9:10,10:15,11:20,12:30,13:45,14:15,15:30}.get(n,999),{2:10,3:15,4:20,5:25,6:30,7:50,14:20,15:30}.get(n,9999)
def distance(u,gain):
 if u=='D1':return np.select([gain>=20,gain>=10],[0.,1.],1.5)
 if u=='D2':return np.select([gain>=30,gain>=15],[1.,1.5],2.)
 return .5+.25*int(u[1]) if u.startswith('A') and not u.startswith('AG') else 1 if u in ('C6','C7') else 1.5
def allowed(u,n,gain):
 t,p=limits(u);return (n<=t)&(gain<p)
def pivot(sign,price,level):return sign*(price-level)>0
@lru_cache(None)
def data(key,i):
 a=x.lookup['C',key];m=a.start+i
 O,H,L,C,_=x.spot['C',a.day,a.idx]
 sl=slice(m,365);U=C[m-1];atr=r.frames[a.idx,a.day,5].loc[str(a.t),'atr']
 masks,_,sts,_,_=r.market(key,i)
 st=next(s for num,s,_ in sts if num==9)
 adverse=a.sign*(U-C[sl])/atr
 assert np.isfinite(adverse).all() and np.isfinite(a.open[i:]).all()
 lo=(L if a.sign==1 else H)[sl]
 return U,atr,adverse,a.sign*(U-lo)/atr,st,masks,a.sign*(C[sl]-O[sl])<0,C[sl]
@lru_cache(None)
def trigger(key,i,u,buy,be):
 a=x.lookup['C',key];U,atr,adv,intra,st,mask,bodies,cl=data(key,i)
 n=np.arange(1,len(cl)+1)
 gain=np.maximum.accumulate(a.high[i:-1])/buy*100-100+1e-9
 prev=r.lag(gain);active=allowed(u,n,prev)
 off=r.first(~active)
 dist=distance(u,prev)
 hit=adv>=dist
 if u=='V0':return None,None,False,None
 if u in ('C2','C6'):hit&=mask['I1']
 if u=='C3':hit&=mask['I8']
 if u in ('C4','C7'):hit&=mask['I6']
 if u=='C5':hit&=bodies&r.lag(bodies)
 if u=='C9':hit=hit&r.lag(hit)
 if u.startswith('AG'):
  j,_=ag.trigger(cl,plans[key,i],a.sign,'A'+u[-1])
  return j,None,False,None
 amb=(active&~allowed(u,n,gain)&hit)
 if u in ('D3','D4'):
  floor=be if u=='D3' else g.up(buy*1.05,a.tick)
  threshold=20 if u=='D3' else 30
  touch=a.low[i:-1]<=floor
  amb|=(prev<threshold)&(gain>=threshold)&touch
  hit|=(prev>=threshold)&touch
 j=r.first(hit&active)
 return j,off,r.first(amb),None if j is None else float(np.broadcast_to(dist,adv.shape)[j])
def decide(base,st,atr):
 return min((t,p,why) for p,(t,why) in enumerate([(base,'parent'),(st,'ST9'),(atr,'ATR')]) if t is not None)[::2]
def choose(group,mode,cash,bp):
 if mode==2:return sorted(group,key=lambda a:a.idx!='SENSEX')
 if mode==1 and len(group)==2 and all(not x.fill_ok(a,0,cash,bp) for a in group):
  scores=[y.prob('C',a.key,a.start,5,30,False) for a in group]
  if all(scores) and scores[1][2]>scores[0][2]:return group[::-1]
 return group
def book(n,bp=25,e=0,l=0,al=0,sl=0,capital=100000):
 mode,use,u,parent=spec[n];cash=capital;rows={};bad=0
 for d in r.days:
  until=-1
  for m,arr in groups[d]:
   if m<until:continue
   order=choose(arr,mode,cash,bp/10000)
   if n in ('P1','P2','P3'):
    ok=[]
    for a in order:
     px=x.spot['C',d,a.idx][0][m]
     if pivot(a.sign,px,a.pivot):ok.append(a)
     elif (bp,e,l,al,sl,capital)==(25,0,0,0,0,100000):reject.append(dict(variant=n,day=d,key=a.key,pivot=a.pivot,observed=px))
    order=ok
   if not order:continue
   a=order[0];i=e+int(n in ('P1','P2','P3'));until=m+i+1
   why=x.fill_ok(a,i,cash,bp/10000)
   if why:bad+=int(why=='cash');continue
   rec=trade(a.key,i,parent,bp,l,al,sl,use,u)
   assert rec['debit']<=cash
   rows[d]=rec;cash+=rec['net'];break
 return rows,bad
@lru_cache(None)
def trade(key,i,parent,bp,l,al,sl,use,u):
 a=x.lookup['C',key]
 z=x.simulate('C',key,parent,0,bp/10000,i,l)
 U,atr,adv,intra,st,*_=data(key,i)
 o,off,amb,dist=trigger(key,i,u,z['buy'],z['be'])
 at=None if o is None else i+o+1
 j=r.first(st) if use else None
 sj=None if j is None else i+j+1
 base=int((z['decision']-a.t)/M)
 decision,why=decide(base,sj,at)
 end=min(len(a.times)-1,decision+(al if why=='ATR' else sl))
 w=z.copy()
 if why!='parent' and end<z['j']:h.close(w,a,end,why,False)
 j=w['j'];dur=j-i
 net,low,high=r.marks(key,i,bp/10000)
 peakidx=np.argmax(high[:dur]);peak=max(0,w['net'],high[peakidx])
 cost=z['debit'];path=np.r_[a.open[i:j]*a.q-cost,w['net']]
 dd=k.draw(path)
 tm=lambda j:a.times[j] if j is not None and j<len(a.times) else None
 adverse=max(0,max(intra[:dur]))
 fees=w['exitfee']+z['entryfee']
 return dict(key=key,day=a.day,index=a.idx,side=a.side,strike=a.strike,expiry=a.expiry,symbol=a.sym,quantity=a.q,entry=z['entry'],buy=z['buy'],debit=cost,underlying=U,atr=atr,stop=U-a.sign*1.5*atr,trigger_distance=dist,adverse_points=adverse*atr,adverse_atr=adverse,close_atr=max(adv[:dur]),high=max(a.high[i:j]),low=min(a.low[i:j]),MFE=max(high[:dur]),MAE=min(low[:dur]),peak=peak,peak_bar=tm(i+peakidx),minutes_to_peak=peakidx,peak_to_exit=dur-peakidx,giveback=peak-w['net'],exit=w['exit'],sell=w['sell'],reason=w['reason'],fees=fees,net=w['net'],ST9=tm(sj),ATR=tm(at),parent_trigger=tm(base),parent_reason=z['reason'],rule_d=z['d_activation'],supertrend=a.flip,daily_breach=z['breach'],limit=z['limit'],overshoot=max(0,-w['net']-z['limit']),gap=(a.close[j-1]-w['raw'])*a.q,off=tm(i+off) if off is not None and off<dur else None,ambiguous=bool(z['ambiguous'] or (amb is not None and amb is not False and amb<dur)),path_hi=max(0,max(path)),path_lo=min(0,min(path)),local_dd=dd,volume_flag=w['volume_flag'])
def init(folder):
 global groups,plans,reject,out
 out=r.out=Path(folder);reject=[];plans={}
 r.build()
 groups={d:[(m,list(gp)) for m,gp in itertools.groupby([a for a in x.sig.get(('C',d),[]) if not a.early and not(a.idx=='SENSEX' and a.expiry[:10]==d)],key=lambda a:a.start)] for d in r.days}
 for d,arr in groups.items():
  for _,group in arr:
   for a in group:
    for i in range(3):
     U=x.spot['C',d,a.idx][3][a.start+i-1]
     plans[a.key,i]=ag.anchors(r.frames5[a.idx],a.t+i*M,a.sign,U)
def reconcile():
 df=pd.read_csv(prior/'trade_details.csv')
 rows=[]
 for n,label,u in [('C11','C11','H0'),('S3','C11 S3','H0'),('C11 ST9','C11','ST9'),('V0','C11 S3','ST9'),('T10','T10 V2','H0'),('P6-R','P6-R','H0'),('T10 ATR','T10 V2','UA1.5'),('P6-R ATR','P6-R','UA1.5')]:
  b,_=book(n);ref=df[(df.parent==label)&(df.variant==u)].set_index('day')
  assert len(b)==len(ref)==18,(n,len(b),len(ref))
  for d,z in b.items():
   for f in ['entry','exit','symbol','buy','sell','net','reason']:
    assert str(z[f])==str(ref.at[d,f]).replace('UA1.5','ATR'),(n,d,f,z[f],ref.at[d,f])
   rows.append(dict(strategy=n,matched=True,**z))
 save('baseline_reconciliation',rows)
 print('144 matched',flush=True)

def metric(b,ds,ref):
 seq=[b[d] for d in ds if d in b]
 net=dd=top=need=0;cap=[];profits=[];peak=matched=0
 for z in seq:
  need=max(need,z['debit']-net);cap.append(z['debit'])
  dd=max(dd,top-net-z['path_lo'],z['local_dd']);top=max(top,net+z['path_hi'])
  net+=z['net'];profits.append(z['net']);peak+=z['peak']
  orig=ref.get(z['day'],{})
  matched+=orig['peak'] if orig.get('key')==z['key'] else z['peak']
 p=np.array(profits);w=sum(p>0);loss=sum(p<0)
 return dict(trades=len(p),wins=w,losses=loss,win_pct=100*w/max(1,len(p)),net=net,avg=net/max(1,len(p)),dd=dd,recovery=net/dd if dd else None,worst=min(p,default=0),capture=100*net/peak if peak else None,matched_capture=100*net/matched if matched else None,need=need,max_debit=max(cap,default=0),avg_debit=np.mean(cap) if cap else 0,days5=sum(p>=5000),days10=sum(p>=10000),overshoot=sum(z['overshoot'] for z in seq),daily=sum(z['reason']=='daily' for z in seq),delta=net-sum(ref[d]['net'] for d in ds if d in ref))
def val(b,d):return b.get(d,{}).get('net',0.)
def compare(name,b,ref):
 rows=[]
 for d in r.days:
  base=ref.get(d,{});z=b.get(d,{})
  if not base and not z:continue
  p=val(b,d);q=val(ref,d);chg=z.get('exit')!=base.get('exit') or z.get('key')!=base.get('key')
  missed=0
  if z and z['key']==base.get('key') and z['exit']<base['exit']:
   a=x.lookup['C',z['key']]
   missed=max(0,q-p,max(r.marks(a.key,0,.0025)[2][a.times.index(z['exit']):a.times.index(base['exit'])])-p)
  rows.append(dict(strategy=name,**dict({'day':d,'net':0},**z),original=q,original_entry=base.get('entry'),original_exit=base.get('exit'),original_reason=base.get('reason'),original_peak=base.get('peak'),delta=p-q,changed=chg,loss_saved=max(0,p-q) if q<0 else 0,reduction_pct=100*(p-q)/-q if q<0 else None,sacrificed=max(0,q-p) if q>0 else 0,flipped=q>0>=p,turned_positive=q<0<p,missed=missed,recovered=missed>0,fee_change=z.get('fees',0)-base.get('fees',0),window_capture=100*p/base['peak'] if base.get('peak') and z.get('key')==base.get('key') else None,actual_capture=100*p/z['peak'] if z.get('peak') else None))
 return rows
def sample(n,b,ref):
 rng=np.random.default_rng(612)
 arrays=np.array([[b.get(d,{}).get(f,0) for d in r.days] for f in ['net','path_hi','path_lo','local_dd']]+[[val(ref,d) for d in r.days]])
 for size in [1,3,5]:
  ix=(rng.integers(25,size=(10000,math.ceil(25/size),1))+np.arange(size)).reshape(10000,-1)[:,:25]%25
  p,H,L,D,q=arrays[:,ix]
  before=p.cumsum(1)-p
  prev=np.maximum.accumulate(np.c_[np.zeros(len(ix)),before+H],axis=1)[:,:-1]
  dd=np.maximum(D,prev-before-L).max(1)
  delta=(p-q).sum(1)
  yield dict(strategy=n,block=size,n=10000,median=np.median(p.sum(1)),p05=np.percentile(p.sum(1),5),dd95=np.percentile(dd,95),median_delta=np.median(delta),under=(delta<0).mean(),lo=np.percentile(delta,2.5),hi=np.percentile(delta,97.5))
import math
def stressrun(books):
 rows=[]
 for bp in [10,25,50,75,100]:
  for e,l,al,sl in [(0,0,0,0)]+[q for i in [1,2] for q in [(i,0,0,0),(0,i,i,i),(0,0,i,0),(0,0,0,i),(i,i,i,i)]]:
   ref=book('V0',bp,e,l,al,sl)[0]
   for n,b in books.items():
    z=book(n,bp,e,l,al,sl)[0];m=metric(z,r.days,ref)
    orig=metric(b,r.days,b)
    rows.append(dict(strategy=n,bp=bp,entry=e,other=l,atr_delay=al,st9_delay=sl,**m,retention=100*m['net']/orig['net'],dd_change=m['dd']-orig['dd'],extra_loss=sum(min(0,val(b,d))-min(0,val(z,d)) for d in r.days),lost_wins=sum(val(b,d)>0>=val(z,d) for d in r.days),reason_changes=sum(z.get(d,{}).get('reason')!=b.get(d,{}).get('reason') for d in r.days),large_delta=sum(val(z,d)-val(b,d) for d in b if val(b,d)>=10000)))
 save('execution_stress_matrix',rows)
 return {z['strategy']:z['net'] for z in rows if z['bp']==50 and z['entry']==z['other']==1}

def analyse(books,stress):
 ref=books['V0'];ds=r.days;allrows=[];metrics=[];board=[];capital=[];targets=[];seen={}
 assert [round(stress[n]) for n in ['V0','C11 ST9','T10 ATR','P6-R ATR']]==[94260,91319,65351,55356]
 for n,b in books.items():
  rows=compare(n,b,ref);allrows.extend(rows)
  best=max([z for z in rows if z['original']<0],key=lambda z:z['loss_saved'])['day']
  winners=sorted(b,key=lambda d:-val(b,d))
  scopes=dict(history=ds[:-1],dec28=[day],combined=ds,ex_save=[d for d in ds if d!=best],ex_top=[d for d in ds if d!=winners[0]],ex_three=[d for d in ds if d not in winners[:3]],Nov=[d for d in ds if d[5:7]=='11'],Dec=[d for d in ds if d[5:7]=='12'])
  m={name:metric(b,D,ref) for name,D in scopes.items()}
  metrics.extend(dict(strategy=n,scope=key,**z) for key,z in m.items())
  p=tuple(val(b,d) for d in ds)
  row=dict(strategy=n,**m['combined'],Nov=m['Nov']['net'],Dec=m['Dec']['net'],historical_delta=m['history']['delta'],ex_save_delta=m['ex_save']['delta'],stress=stress[n],stress_delta=stress[n]-stress['V0'],equivalent=seen.setdefault(p,n),saved=sum(z['loss_saved'] for z in rows),sacrificed=sum(z['sacrificed'] for z in rows),flips=sum(z['flipped'] for z in rows),major_lost=sum(z['original']>=10000>z['net'] for z in rows),after_off_loss=sum(max(0,val(books['V1'],d)-val(b,d)) for d in b if b[d]['off']),after_off_delta=sum(val(b,d)-val(books['V1'],d) for d in b if b[d]['off']),two_case_capture=metric(b,['2026-11-05','2026-12-22'],ref)['matched_capture'])
  board.append(row)
  for cap in (50000,75000,100000,125000,150000):
   z,bad=book(n,capital=cap);a=metric(z,ds,ref)
   capital.append(dict(strategy=n,capital=cap,**a,dd_pct=100*a['dd']/cap,worst_pct=100*a['worst']/cap,ending=cap+a['net'],rejections=bad,per_rupee=a['net']/sum(w['debit'] for w in z.values())))
  for t in [2000,3000,5000,7500,10000,15000,20000,-5000,-7000,-10000]:
   count=sum(v>=t if t>0 else v<=t for v in p)
   targets.append(dict(strategy=n,threshold=t,count=count,active_pct=100*count/len(b),session_pct=4*count))
 a=pd.DataFrame(board).set_index('strategy',drop=False)
 save('complete_leaderboard',board);save('monthly_performance',metrics);save('capital_requirements',capital);save('daily_profit_targets',targets)
 save('daily_pnl_comparison',[dict(day=d,**{n:val(b,d) for n,b in books.items()}) for d in ds])
 save('pivot_rejections',reject)
 df=pd.DataFrame(allrows)
 save('peak_profit_capture',df);save('winning_trade_preservation',df[df.original>0]);save('losing_trade_protection',df[df.original<0]);save('changed_trades',df[df.changed])
 save('winner_bands',[dict(strategy=n,threshold=t,count=len(f),flips=f.flipped.sum(),sacrificed=f.sacrificed.sum(),delta=f.delta.sum()) for n in books for t in [5000,10000,15000,20000] for f in [df[(df.strategy==n)&(df.original>t)]]])
 for d,file in [('2026-11-05','nov05'),('2026-12-22','dec22'),(day,'dec28')]:save(file+'_trade_comparison',df[df.day==d])
 forensic=[]
 for d,z in ref.items():
  w=books['V1'][d]
  hit=w['ATR'] and w['ATR']<=z['exit']
  forensic.append(dict(**z,triggered=bool(hit),first_atr=w['ATR'] if hit else None,atr_sell=w['sell'] if w['reason']=='ATR' else None,new_exit=w['exit'],revised=w['net'],delta=w['net']-z['net'],saved=max(0,w['net']-z['net']) if z['net']<0 else 0,sacrificed=max(0,z['net']-w['net']) if z['net']>0 else 0))
 save('all_18_trade_forensics',forensic)
 save('atr_trigger_analysis',[dict(winner=win,distance=t,total=len(f),intrabar=sum(z['adverse_atr']>t for z in f),close=sum(z['close_atr']>t for z in f)) for t in [.5,.75,1,1.25,1.5,1.75,2,2.5] for win in [True,False] for f in [[z for z in forensic if (z['net']>0)==win]]])
 families={'time_limited_atr':['V'+str(i) for i in range(8,14)],'profit_limited_atr':['V'+str(i) for i in range(2,8)],'conditional_atr':['C'+str(i) for i in range(1,10)],'progressive_protection':['D'+str(i) for i in range(1,5)],'pivot_revalidation':['P1','P2','P3'],'atr_distance_sensitivity':['A'+str(i) for i in range(1,9)],'factorial_component_analysis':factor}
 picks=[]
 for key,names in families.items():
  save(key+('' if key in ('atr_distance_sensitivity','factorial_component_analysis') else '_results'),a.loc[names])
  picks.append(min(names,key=lambda n:(-a.at[n,'net'],a.at[n,'dd'],n)))
 sel=['C11','S3','C11 ST9','V0','S3 ATR','C11 ST9 ATR','V1',*picks[:3],'T10 ATR','P6-R ATR']
 save('comparison',a.loc[sel]);save('selected_daily',read('daily_pnl_comparison')[['day',*sel]])
 save('paired_bootstrap_results',[z for n in dict.fromkeys(sel+picks+families['atr_distance_sensitivity']) for z in sample(n,books[n],ref)])
 save('component_effects',[dict(component=n,metric=field,effect=np.mean([a.at[factor[j+bit],field]-a.at[factor[j],field] for j in range(8) if not j&bit])) for n,bit in [('S3',4),('ST9',2),('ATR',1)] for field in ['net','dd','worst','stress']])
 hashes=json.loads((out/'research_configuration.json').read_text(encoding='utf8'))['hashes']
 assert all(sha(Path(p))==s for p,s in hashes.items())
 write('preservation.txt',str(len(hashes))+' original files verified')
def run():
 init(sys.argv[1])
 assert sha(out/'research_configuration.json')==(out/'registry.sha256').read_text()
 reconcile()
 books={n:book(n)[0] for n in spec}
 if '--reuse' in sys.argv:
  q=read('execution_stress_matrix')
  stress=q.query('bp==50 and entry==1 and other==1').set_index('strategy').net.to_dict()
 else:stress=stressrun(books)
 analyse(books,stress)
if __name__=='__main__' and '--report' not in sys.argv:run()
def visuals():
 b=read('complete_leaderboard').set_index('strategy')
 daily=read('daily_pnl_comparison')
 names=['V0','V1','V11','C3','D4','P3']
 chart('equity','Cumulative net · INR',daily.day.str[5:].tolist(),{s:daily[s].cumsum() for s in ['V0','V1','P3']})
 chart('daily','Session net · INR',daily.day.str[5:].tolist(),{s:daily[s] for s in ['V0','V1','P3']},True)
 for n,title,cols in [('dd','Maximum intraday drawdown · INR',['dd']),('tradeoffs','Losses avoided and profits lost · INR',['saved','sacrificed']),('capture','Peak capture · %',['capture','matched_capture'])]:
  chart(n,title,names,{c:b.loc[names,c] for c in cols},True)
 for f in ['net','dd']:chart('distance_'+f,'ATR multiple vs '+f+' · INR',[str(.75+.25*i) for i in range(8)],{f:b.loc[['A'+str(i) for i in range(1,9)],f]})
 for code in ['nov05','dec22','dec28']:
  z=read(code+'_trade_comparison').set_index('strategy')
  w=z.loc['V0']
  a=x.lookup['C',w.key]
  length=int((pd.Timestamp(w.exit)-a.t)/M)+1
  marks=[(length-1,'V0')]
  if code=='dec28':marks.insert(0,(6,'ATR exit'))
  else:marks=[(length-1,'Both exit')]
  chart(code,w.day+' · '+w.symbol+' option opens', [str(t)[11:16] for t in a.times[:length]],{'Premium':a.open[:length],'Entry':[w.buy]*length},markers=marks)
 s=read('execution_stress_matrix')
 svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 890 420" font-family="Arial"><rect width="100%" height="100%" fill="white"/>']
 def label(x,y,t):svg.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-size="14">{t}</text>')
 label(440,25,'Net INR · slippage per side and one minute delay on both legs')
 for j,bp in enumerate([10,25,50,75,100]):
  X=150+145*j;label(X+65,54,str(bp)+' bp')
  for i,n in enumerate(names):
   Y=65+55*i;val=s[(s.strategy==n)&(s.bp==bp)&(s.entry==1)&(s.other==1)].net.iloc[0]
   if j==0:label(80,Y+29,n)
   svg.append(f'<rect x="{X}" y="{Y}" width="132" height="48" fill="hsl({max(0,min(160,(val-60000)/600))},60%,80%)"/>')
   label(X+65,Y+29,f'{val:,.0f}')
 write('stress.svg',''.join(svg)+'</svg>')
 svg=svg[:1];label(440,25,'Drawdown (horizontal) versus net profit (vertical) · INR')
 for i in range(6):
  label(105+140*i,398,str(10000+4000*i));label(52,360-60*i,str(25000+25000*i))
 for n,row in b.iterrows():
  X=105+(row.dd-10000)*.035;Y=360-(row.net-25000)*.0024
  svg.append(f'<circle cx="{X}" cy="{Y}" r="5" fill="#166a91" opacity=".6"><title>{n} {row.net}</title></circle>')
  if n in ['V0','V1','P3','A1','C11','P6-R ATR']:label(X,Y-10,n)
 write('risk_return.svg',''.join(svg)+'</svg>')
def report():
 a=read('complete_leaderboard').set_index('strategy')
 q=read('execution_stress_matrix')
 control=q.query('bp==25 and entry==1 and other==0 and atr_delay==0 and st9_delay==0').set_index('strategy')
 save('pivot_delay_controls',[dict(variant=n,control=u,delayed_control=control.at[u,'net'],net=a.at[n,'net'],increment=a.at[n,'net']-control.at[u,'net']) for n,u in [('P1','V0'),('P2','V1'),('P3','V10')]])
 save('pivot_rejections',read('pivot_rejections').drop_duplicates())
 save('paper_candidates_daily',read('daily_pnl_comparison')[['day','V0','V1','V10','V11','V12','V2','C3','P3']])
 write('atr_implementation_audit.md',"""# ATR and execution
Both Phase 6.11 parents use UA1.5 from market() on underlying prices. Wilder ATR(14) uses the simple mean of 14 true ranges then 13/14 carry, computed on completed five-minute blocks following the corrected archive resets. Freeze the ATR of the completed signal bar even under entry latency. U is the last completed one-minute close before fill. CE stop U minus 1.5 ATR, PE plus. On each fully held minute, trigger at or beyond the boundary on close. No low/high trigger. Next available modeled option open, tick-rounded adversely, with charges and scenario lag. Frozen until exit for V1. The original ST10,3 and added ST7,2 use completed five-minute bars. ST9 is the earlier study's adverse state check. Rule D uses 50% appreciation, three minutes of stagnation and five-minute decisions. The earlier of parent, ST9 and ATR confirmations wins. Ties retain parent then ST9, and 15:20 caps latency.
 
Gain gates use prior completed premium highs. A gain and breach in one candle leave the adverse stop in force. D1 and D2 ratchet the underlying threshold. D3 and D4 retain ATR while adding option floors from the following bar. V7 uses the prior high hitting Rule D activation. C3 requires a simultaneous RSI50 crossing. C5 uses consecutive adverse bodies. C1, C8, A4 and V1 duplicate the same test. ATR timestamps after actual exit are hypothetical. The forensics file limits first_atr to the original holding period. Daily overshoot uses actual net beyond the daily limit. Gap is prior close less raw sale times quantity. Underlying levels cannot guarantee option fills.""")
 write('data_quality_report.md',"""# Scope and limitations
25 available sessions, 18 baseline trades. No interpolation of missing sessions. ₹100,000 per configuration, actual two-lot quantities and transaction charges. Capital paths replay each date with affordable fills and at most one position. MTM follows earlier minute-open marks less debit with realized net at exit. DD percentages use starting capital. Need is the maximum cash shortfall before opening capital on that historical path. Daily denominators include seven idle sessions for V0. All 144 benchmark trades reconciled.
 
P1–P3 observe the underlying signal-minute open then wait one full minute before option fill plus latency. Bar ordering and liquidity require tick validation. The simulation uses no depth model. Low-volume exits flagged in the trade ledger. V0 peak windows apply to matching signal keys. Different entries use own opportunities in the aggregate and unmatched individual reference capture is blank. Opportunity highs are hindsight marks. Every new rule is development research. Multiple comparisons, shared trades and sparse dates materially limit inference. Bootstrap samples fixed paired sessions in circular blocks with within-day MTM extremes and drawdown. Intervals are conditional on selection. No adjustment for multiple testing.""")
 write('paper_forward_recommendation.md',"""# Keep V0 unchanged
Shadow V11 against V0 on new dates, with V2 as an equivalent historical comparison. Observe P3 separately alongside V10 with an identical extra minute of entry delay. Record actual quote ordering, depth, replacement signals and costs. Freeze rules before observation. No live deployment.""")
 b=read('comparison');daily=read('selected_daily')
 write('KINGMAKER_PHASE6_12_FINAL_REPORT.md',"""# KINGMAKER 6.12 · Hybrid replay

**Retain V0. Shadow the 20-minute V11 and separately test the P3 entry hypothesis.** V1 saved ₹9,861.01 across three losses, ₹3,010.20 excluding December 28. All 13 winners survived with identical profits. No losing day became profitable. Drawdown fell 14.1% to ₹15,214.79, missing ₹15,000. The 20- and 30-minute gates and +10% gate matched V1 under normal conditions. Each beat V0 by ₹16,406.94 under combined stress while full-time V1 lagged by ₹5,078.49. The 15-minute gate missed ₹512.51 on Nov 13. Removing protection can expose a later reversal. Compare after_off_loss and after_off_delta versus V1 in the leaderboard. Conditional C3 added only ₹71.37 versus V1. D4 got DD below ₹15,000 but lagged under combined stress.

## Cases
- Nov 5 S3 selected SENSEX 79000 CE at 09:20 for ₹821.95 × 40. Range ₹790.35–1,418.20, peak 13:48. Rule D exit at 13:55 for ₹1,362.20 kept ₹21,446.47. Choosing SENSEX instead of NIFTY added ₹4,137.06 holding ST9 constant. Original C11 ST9 on NIFTY earned ₹17,309.41 versus ₹2,556.82 with earlier locks.
- Dec 22 SENSEX 83700 PE at 09:25 for ₹832.55 × 40. Range ₹782–1,519.55, peak 12:41. Rule D at 12:45 for ₹1,472.45 kept ₹25,423.99. Together the winners kept 92.46% of their after-cost peak opportunity.
- Dec 28 NIFTY 25450 PE, 09:30 at ₹239.90 × 130, peak ₹261.30 (+8.92%). The 25,178.65 signal was only 0.37 below S1. The 09:35 candle closed above the adverse boundary at 09:36. V1 sold at ₹209.90 for −₹4,013.66 instead of ₹157.10 at 10:19 for −₹10,864.47. This supplied 69.5% of V1 improvement.

## Selection and sensitivity
The largest average factorial profit effect was S3 (+₹11,594). ST9 reduced drawdown most (₹5,242), ATR reduced worst loss most (₹5,145). These are marginal effects averaged over the other switches. ST9 reduced ATR incremental profit by ₹1,563.47 with or without S3. With ST9, S3 beat SENSEX priority by only ₹850 in standard execution and trailed it in stress. S3 and ordinary priority gained equally from ATR here. No reliable superiority established.
 
1.5 ATR led standard recovery among fixed distances. Two winners crossed it intraminute but none closed beyond. At 1.25 two winners flipped. The 1.5–2.0 range kept normal winners, yet stress was mixed. 2.0 retained ₹1,07,124 stressed net. No unique stable optimum. AG2 confirmed swing matched V0. AG3 and AG4 R-based protection each earned about ₹91,243. The prior obstruction diagnostic remains informational. No ceiling or veto applied.

P3 led raw net and combined stress. Both P1 and P3 recorded 11 days above or equal to ₹5k and nine above or equal to ₹10k. Comparing P3 with V10 under the same extra minute, the advantage comes from two rejections. Nov 19 was replaced by a noon NIFTY CE earning ₹13,086.49. Dec 28 had no replacement. P3's paired 95% intervals include zero for every block size. Its entry timing is approximate. The lowest overall DD belongs to P6-R ATR, with P2 and P3 lowest among new hybrids. See pivot_delay_controls.csv. V0 is S3 plus ST9. V1 adds continuous ATR. V11 uses 20 minutes, V2 deactivates at +10%, C3 requires an RSI cross. Gross turnover and prospective depth remain unverified.

## Results, INR

"""+table(b,'strategy trades wins losses win_pct Nov Dec net avg dd recovery worst capture need stress')+"""

## Changed trades, V1 versus V0

"""+table(read('changed_trades').query("strategy=='V1'"),'day original_exit exit sell original net delta')+"""

## All sessions

"""+table(daily.rename(columns=lambda s:s.replace(' ','_')),' '.join(c.replace(' ','_') for c in daily.columns))+'\n\n'+ '\n\n'.join('!['+p.stem+']('+p.name+')' for p in sorted(out.glob('*.svg'))))


if __name__=='__main__':
 if '--report' in sys.argv:
  out=r.out=Path(sys.argv[1])
  ag.y.load()
  import pickle
  with (ag.last/'replay.tmp').open('rb') as file:_,pool,_=pickle.load(file)
  for a in pool['C',day]:x.lookup['C',a.key]=a
 visuals();report()
