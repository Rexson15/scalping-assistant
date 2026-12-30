"""Isolated offline Phase 6.11. Run with -B from project root."""
import kingmaker_6_11_agpro_research as ag
from kingmaker_6_11_agpro_research import x,y,k,v,h,g,M,root,old,last,day,parents,sha,np,pd,datetime,Path,sys,json
from collections import defaultdict
from functools import lru_cache
import itertools,subprocess,math,zipfile
source=Path(r"C:\Users\rexso\.codex\attachments\d91dfd43-6515-4fbf-96af-9cffde063025\Pasted text.txt")
K=v.k
def save(name,rows):pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def read(name):return pd.read_csv(out/(name+'.csv'))
def write(name,s):(out/name).write_text(s,encoding='utf8')
definitions="""Freeze all requested IDs. 1m unless stated. Completed post-fill bars only, event times at end IST. Original exits always active, win execution ties. ST1-10 adverse direction on completed bar, two means two consecutive, losing and pre-arm are separate gates. ST0 is parent. ST5=1, ST8=2. Pre-arm ends at first lock or Rule D. A/B/C/D are states, B across breached band toward center. I7 return state, I8/9 actual crossings. Swing 2 left/right rightmost ties, PA3 last two confirmed highs and lows, PA4/5 wick break, PA8 prior pivot failure then close beyond swing. Premium stops and locks use lows, money stops net liquidation low. EP locks effective next bar, EP9/10 prior high then close below entry with A / M2 alone. TF5 adverse RSI slope, TF7 previous positive liquidation then nonpositive and D. ATR underlying 5m Wilder 14 last completed close vs subsequent 1m closes. Option ATR 14 contiguous prior session-local minutes, low trigger, unavailable retains original. H1 ST1 and A, H2 ST2 losing, H3-5 M2/1 M2/3 M3/1, H6 D losing, H7 A+C, H8/9 either listed trigger, H10 armed then close below buy with A, H11 TF1, H12 ST1 pre-arm. Hybrid list fixed, no further combinations. Filters remove failing signals before same-day selection. Stress all at 50bp +1 both. Per parent take best combined net among 20% DD reduction, 95% net, improved worst, 90% winners retained, positive historical delta and stress net, otherwise highest historical delta as failed diagnostic. Tie ascending ID. Resample fixed paired days with circular blocks. All exploratory."""
def freeze():
 global out
 out=root/('reversal_611_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
 out.mkdir()
 files=[*Path('.').glob('*.py'),*Path('adaptive_paper_v2').glob('*.py'),*root.glob('candles/*minute*.csv'),*old.glob('*.csv'),*y.prior.glob('*.csv'),*last.glob('*.csv'),root/'kite_instruments.csv',last/'replay.tmp',y.prior/'replay.tmp',*root.glob('four_strategy_comparison_20261228/*.csv')]
 hashes={str(p):sha(p) for p in files if '6_11_reversal' not in p.name}
 write('research_configuration.json',json.dumps(dict(request=source.read_text(encoding='utf-8-sig'),rules=definitions,parents=x.b.parents,hashes=hashes),indent=2,ensure_ascii=False))
 write('registry.sha256',sha(out/'research_configuration.json'))
 print(out)
if __name__=='__main__' and '--freeze' in sys.argv:
 freeze()
 sys.exit()
def atr(H,L,C,n=14):
 prev=np.r_[C[0],C[:-1]]
 tr=np.maximum(H,prev)-np.minimum(L,prev)
 r=np.full(len(C),np.nan)
 if len(C)>=n:
  r[n-1]=tr[:n].mean()
  for i in range(n,len(C)):r[i]=r[i-1]+(tr[i]-r[i-1])/n
 return r
def st(H,L,C,n=10,f=3):
 a=atr(H,L,C,n)
 line=np.full(len(C),np.nan);direction=line.copy()
 for i in range(n-1,len(C)):
  mid=(H[i]+L[i])/2
  u,b=mid+f*a[i],mid-f*a[i]
  if i==n-1:up,dn,s=u,b,1
  else:
   if C[i]>up and s<0:s=1
   elif C[i]<dn and s>0:s=-1
   up=u if C[i-1]>up else min(u,up)
   dn=b if C[i-1]<dn else max(b,dn)
  direction[i]=s;line[i]=dn if s==1 else up
 return line,direction
def swing(a):
 r=np.full(len(a),np.nan);q=r.copy();new=np.zeros(len(a),bool)
 for i in range(4,len(a)):
  r[i],q[i]=r[i-1],q[i-1]
  if a[i-2]>=max(a[i-4:i-2]) and a[i-2]>max(a[i-1:i+1]):
   r[i],q[i],new[i]=a[i-2],r[i-1],True
 return r,q,new
def sar(H,L):
 b=True;e=H[0];p=L[0];a=.02;res=[p]
 for i in range(1,len(H)):
  p+=a*(e-p)
  p=min(p,*L[max(0,i-2):i]) if b else max(p,*H[max(0,i-2):i])
  if (L[i]<p if b else H[i]>p):b,p,e,a=not b,e,L[i] if b else H[i],.02
  elif (H[i]>e if b else L[i]<e):e,a=H[i] if b else L[i],min(.2,a+.02)
  res.append(p)
 return res
def indicators(df):
 H,L,C=[df[n].to_numpy(float) for n in ['high','low','close']]
 df['atr']=atr(H,L,C)
 df['ST'],df['dir']=st(H,L,C)
 df['fast7']=st(H,L,C,7,2)[1];df['fast10']=st(H,L,C,10,2)[1]
 prod=K.calculate_indicators(df.to_dict('records'))
 df['production']=[z.supertrend for z in prod];df['production_dir']=[z.supertrend_direction for z in prod]
 df['rsi']=[z.rsi for z in prod]
 df['upper']=[z.bollinger_upper for z in prod];df['lower']=[z.bollinger_lower for z in prod]
 df['mid']=(df.upper+df.lower)/2
 df['sar']=sar(H,L)
 for n in (5,9,13,21,50):df['ema'+str(n)]=df.close.ewm(span=n,adjust=False).mean()
 for name,A in [('hi',H),('lo',-L)]:
  df[name],df[name+'prev'],df[name+'new']=swing(A)
 df['lo']*=-1;df['loprev']*=-1
 df['timestamp_ok']=[str(z.timestamp)==t for z,t in zip(prod,df.timestamp)]
 return df
def build():
 global days,frames,raw,frames5
 ag.out=out;ag.recon=[]
 frames5,raw=ag.setup()
 days=x.days['C'];frames={};audit=[]
 for idx in ['NIFTY','SENSEX']:
  for F in (1,3,5):
   bars=pd.DataFrame(y.bars(raw,set(),'C',idx,F))
   for _,b in bars.groupby((bars.day>='2026-12-14').astype(int)+(bars.day>='2026-12-21').astype(int)):
    df=indicators(b.reset_index(drop=True).copy())
    part=df[['timestamp','ST','dir','production','production_dir','timestamp_ok']].copy()
    part['index']=idx;part['frame']=F
    part['match']=np.isclose(df.ST,df.production,atol=1e-7,rtol=0,equal_nan=True)&np.isclose(df.dir,df.production_dir,equal_nan=True)&df.timestamp_ok
    audit.append(part)
    for date,grp in df.groupby('day'):
     if date in days:
      i=grp.index[0]
      frames[idx,date,F]=df.iloc[max(0,i-10):grp.index[-1]+1].set_index('timestamp')
 save('supertrend_implementation_audit',pd.concat(audit))
 assert all(z.match.all() for z in audit)
 for label in parents:
  book=ag.baseline(label,.0025,0)
  assert len(book)==18 and sum(z['net']>0 for z in book.values())==[12,12,13,15][list(parents).index(label)]
  for date,z in book.items():
   a=x.lookup['C',z['key']]
   f=frames[a.idx,date,5]
   after=f[(f.index>str(a.t))&(f.dir==-a.sign)]
   flip=min(datetime.fromisoformat(after.index[0]) if len(after) else a.times[-1],a.times[-1])
   assert flip==a.flip,(date,flip,a.flip)
 save('baseline_trades',ag.recon)
 auditday()
 print('Baseline and indicator checks complete',flush=True)
def auditday():
 df=pd.read_csv(root/'candles/market_day_1minute_20261228.csv',low_memory=False)
 b=df[df['index']=='NIFTY']
 assert set(b[b.option_type=='INDEX'].instrument_token)=={256265}
 q=b[b.option_type.isin(['CE','PE'])]
 assert not q.duplicated(['instrument_token','timestamp']).any()
 pairs=[]
 for tm in ['09:29','09:30','09:31','10:18','10:19']:
  m=b[b.timestamp==day+' '+tm+':00']
  for field in ['open','close']:
   spot=m[m.option_type=='INDEX'][field].iloc[0]
   chain=m[(m.expiry=='2026-12-29')&m.strike.between(25000,25600)]
   p=chain.pivot(index='strike',columns='option_type',values=field).dropna()
   p['synthetic']=p.index+p.CE-p.PE;p['spot']=spot;p['basis']=p.synthetic-spot
   pairs.append(p.assign(time=tm,field=field).reset_index())
 save('parity',pd.concat(pairs))
 z=next(z for z in ag.recon if z['date']==day)
 assert z['debit']==31224.65 and z['minutes']==49 and z['quantity']==130
 chain=q[(q.timestamp==day+' 09:29:00')&(q.option_type=='PE')].copy()
 chain['distance']=(chain.close-251.7865).abs()
 assert chain.sort_values('distance').iloc[0].symbol==z['symbol']
 assert z['entryfee']==g.fee('NIFTY',239.9,130,True) and z['exitfee']==g.fee('NIFTY',157.1,130,False)
 save('dec28_trade_reconstruction',[z])
 p=pairs[2]
 write('dec28_data_integrity_audit.md',f"""# December 28 integrity
NIFTY 256265 and put 16393218 match. See alignment.csv and parity.csv. Archived timestamps are IST minute starts per download_market_day.py. The 09:25–09:29 signal closed at 25,178.65, 0.3667 below S1. Selection used the 09:29 minute close nearest 1% premium. At 09:30 the index opened 0.55 higher. Strike less spot was 270.80 vs put open 239.30, a 31.50 gap before modeled slippage. The 31.45 headline mixes the signal close and simulated fill. Same-strike call 21.15 implies an unadjusted synthetic forward of 25,231.85, or +52.65 vs spot. Median across {len(p)} nearby pairs was {p.synthetic.median():,.2f}. Cross-strike agreement supports a common basis. No synchronized ticks, discount curve or futures series in this session file. Exact basis, carry, staleness and executable depth cannot be verified. One day to expiry. Active volume and matching OHLC chronology support candle simulation only.
Two lots of 65. Entry 239.30 to 239.90, exit 157.50 to 157.10, fees {z['entryfee']} and {z['exitfee']}. Peak 261.30 gross +2,782. Final net −10,864.47. No mapping or time error found.""")
@lru_cache(None)
def optionatr(key,i):
 a=x.lookup['C',key]
 b=raw[a.idx,a.day]
 path=root/'candles/market_day_1minute_20261228.csv' if a.day==day else sources[a.day]
 f=optiondata(path,a.sym,a.day)
 times=[str(a.times[i]-m*M) for m in range(a.start+i,0,-1)]
 rows=[]
 for t in reversed(times):
  if t not in f:break
  rows.append(f[t])
 if len(rows)<14:return np.nan
 return atr(*np.array(rows[::-1]).T)[-1]
@lru_cache(None)
def optiondata(path,sym,date):
 import csv
 with path.open(encoding='utf-8-sig') as f:
  return {r['timestamp']:tuple(float(r[n]) for n in ('high','low','close')) for r in csv.DictReader(f) if r['symbol']==sym and r['timestamp'][:10]==date}
def sources_init():
 global sources
 sources={r.day:(v.v.LEGACY_CANDLES if r.day<'2026-12-21' else v.v.RECENT_CANDLES)/r.source for r in x.ref('session_coverage').query("cohort=='A' and index=='NIFTY'").itertuples()}
 sources['2026-11-13']=root/'candles/historical_1minute_20261120.csv'

def lag(z,n=1):
 return np.r_[np.zeros(n,dtype=z.dtype),z][0:len(z)]
def cross(z,prev):return (z>0)&(prev<=0)
def first(z):
 w=np.flatnonzero(z)
 return w[0].item() if len(w) else None
@lru_cache(None)
def features(key):
 a=x.lookup['C',key]
 b=frames[a.idx,a.day,5];j=b.index.get_loc(str(a.t));r=b.iloc[j]
 size=r.high-r.low;body=abs(r.close-r.open)/size
 return dict(distance=a.sign*(r.close-a.pivot),pct=100*a.sign*(r.close-a.pivot)/a.pivot,norm=a.sign*(r.close-a.pivot)/r.atr,body=100*body,wick=100*(1-body),location=(r.close-r.low)/size,momentum=a.sign*(b.iloc[j-1].close-b.iloc[j-4].close),two=a.sign*(b.iloc[j-1].close-a.pivot)>0)
@lru_cache(None)
def market(key,i):
 a=x.lookup['C',key];d=-a.sign;t=a.times[i];n=len(a.times)-1-i
 sig=frames[a.idx,a.day,5].loc[str(a.t)]
 level=sig.high if d==1 else sig.low
 masks={};counts={};sts=[];ev={}
 for F in [1,3,5]:
  df=frames[a.idx,a.day,F]
  f=df[(df.index>=str(t+F*M))&(df.index<=str(a.times[-1]))]
  j=df.index.get_loc(f.index[0])
  pos=np.array([int((datetime.fromisoformat(w)-t)/M)-1 for w in f.index],int)
  def spread(z):
   b=np.zeros(n,bool);b[pos]=z;return b
  C=f.close.values
  A=d*(C-a.pivot)>0
  B=d*(C-(f.lower if d==1 else f.upper).values)>0
  R=d*(f.rsi.values-50)>0
  D=d*(C-level)>0
  count=A.astype(int)+B+R+D
  counts[F]=np.zeros(n,int);counts[F][pos]=count
  for u,q in enumerate([count>=1,count>=2,count>=3,count>=4,(count>=2)&lag(count>=2),(count>=3)&lag(count>=3)],1):masks[f'M{u}_{F}']=spread(q)
  masks[{1:'I1',3:'I2',5:'I3'}[F]]=spread(A)
  for col,id_ in zip(['dir','fast7','fast10'],{1:[1,3,4],3:[2,6,7],5:[0,9,10]}[F]):
   b=f[col].values==d
   sts.append((id_,spread(b),spread(b&lag(b))))
   if col=='dir':ev['ST flip '+str(F)]=spread(b&(df[col].values[j-1:j-1+len(f)]==-d))
  if F!=1:continue
  def prev(name):return df[name].values[j-1:j-1+n]
  O,H,L=f.open.values,f.high.values,f.low.values
  X=H if d==1 else L
  rsi=f.rsi.values
  adverse=d*(C-O)>0
  masks.update(I4=A&lag(A),I5=d*(X-level)>0,I6=D,I7=B,I8=cross(d*(rsi-50),d*(prev('rsi')-50)),I9=cross(d*(rsi-50)-5,d*(prev('rsi')-50)-5),I10=d*(C-f.mid.values)>0)
  side='hi' if d==1 else 'lo'
  structure=d*(C-prev(side))>0
  masks.update(PA1=adverse&lag(adverse),PA2=adverse&lag(adverse)&lag(adverse,2),
    PA3=(d*(f.hi-f.hiprev).values>0)&(d*(f.lo-f.loprev).values>0)&(f.hinew|f.lonew).values,
    PA4=d*(X-prev(side))>0,PA5=d*X>(d*df['high' if d==1 else 'low']).rolling(3).max().shift().loc[f.index].values,
    PA6=(d*(C-O)>.6*(H-L))&(H-L>prev('atr')),
    PA7=adverse&(d*(prev('close')-prev('open'))<0)&(d*(O-prev('close'))<=0)&(d*(C-prev('open'))>=0),
    PA8=structure&lag(np.maximum.accumulate(A)))
  slope=d*(rsi-prev('rsi'))>0
  ev.update({'pivot wick':d*(X-a.pivot)>0,'RSI recovery':slope,'RSI45':cross(rsi-45,prev('rsi')-45),'EMA5/13':cross((f.ema5-f.ema13).values,prev('ema5')-prev('ema13')),'EMA9/21':cross((f.ema9-f.ema21).values,prev('ema9')-prev('ema21')),'SAR':cross(C-f.sar.values,prev('close')-prev('sar')),'higher low':(f.lonew&(f.lo>f.loprev)).values,'higher high':(f.hinew&(f.hi>f.hiprev)).values,'structure':structure,'band cross':B&(d*(prev('close')-prev('lower' if d==1 else 'upper'))<=0)})
  for mult in [.5,.75,1,1.5,2]:
   masks['UA'+str(mult)]=d*(C-prev('close')[0])>=mult*sig.atr
 return masks,counts,sts,ev,slope
@lru_cache(None)
def marks(key,i,rate):
 a=x.lookup['C',key]
 z=dict(buy=h.price(a.open[i],rate,True,a.tick),rate=rate)
 z['entryfee']=g.fee(a.idx,z['buy'],a.q,True)
 return [np.array([k.mark(a,z,p) for p in ar[i:-1]]) for ar in [a.close,a.low,a.high]]
def signals(a,z):
 i=z['i'];b=z['buy'];lo=a.low[i:-1];hi=a.high[i:-1];cl=a.close[i:-1]
 net,low,high=marks(a.key,i,z['rate'])
 common,cnt,sts,ev,slope=market(a.key,i)
 masks=common.copy();amb={};threshold={}
 minutes=np.arange(1,len(lo)+1)
 pre=minutes<min([int((t-z['entry'])/M) for t in (z['lock_activation'],z['d_activation']) if t]+[1000])
 lose=net<0
 for name,m in common.items():
  if name.startswith('M'):
   for tail,gate in [('pre',pre),('loss',lose),('15',minutes<=15),('30',minutes<=30)]:masks[name+'_'+tail]=m&gate
 masks['H0']=masks['ST0']=np.zeros(len(lo),bool)
 for id_,st1,st2 in sts:
  if not id_:continue
  for num in [id_]+({1:[5],2:[8]}.get(id_,[])):
   key='ST'+str(num)
   masks[key]=st1;masks[key+'_two']=st2;masks[key+'_loss']=st1&lose;masks[key+'_pre']=st1&pre
 for p in [5,7.5,10,12.5,15,17.5,20,25]:
  name='P'+str(p);masks[name]=lo<=b*(1-p/100)+1e-8;threshold[name]=b*p*a.q/100
 for p in range(2000,7001,1000):masks['L'+str(p)]=low<=-p;threshold['L'+str(p)]=p
 oa=optionatr(a.key,i)
 for p in [1,1.5,2,2.5]:masks['OA'+str(p)]=lo<=b-p*oa
 peak=np.maximum.accumulate(hi)
 armed=lambda p:lag(peak>=b*(1+p/100)-1e-8)
 for j,(gain,floor) in enumerate([(5,0),(7.5,0),(10,0),(12.5,0),(7.5,2),(10,3),(12.5,5),(10,None)],1):
  stop=z['be'] if floor is None else b*(1+floor/100)
  name='EP'+str(j)
  masks[name]=armed(gain)&(lo<=stop)
  amb[name]=first((~armed(gain))&(hi>=b*(1+gain/100))&(lo<=stop))
  threshold[name]=(b-stop)*a.q
 A=masks['I1'];D=masks['I6'];two=cnt[1]>=2
 masks.update(EP9=armed(5)&(cl<b)&A,EP10=armed(5)&two,
 TF1=(minutes==5)&lose&A,TF2=(minutes==10)&lose&A,TF3=(minutes==10)&lose&(peak<=1.05*b),
 TF4=(minutes==15)&lose&two,TF5=(minutes==20)&lose&slope,TF6=(minutes<=5)&masks['P10'],
 TF7=lag(np.maximum.accumulate(high)>0)&(net<=0)&D)
 masks.update(H1=masks['ST1']&A,H2=masks['ST2_loss'],H3=two,H4=masks['M2_3'],H5=masks['M3_1'],H6=D&lose,H8=masks['P15']|two,H9=masks['P10']|masks['M2_3'],H10=armed(7.5)&(cl<b)&A,H11=masks['TF1'],H12=masks['ST1_pre'])
 masks['H7']=A&(cnt[1]-A.astype(int)-masks['I7']-D>=1)
 return masks,ev,threshold,amb,oa
def forensic(a,z,masks,ev):
 i=z['i'];j=z['j'];b=z['buy']
 net,low,high=marks(a.key,i,z['rate'])
 peak=np.argmax(a.high[:j])
 events={**masks,**ev}
 events.update({'peak hindsight':np.arange(len(net))==peak,'retreat hindsight':(np.arange(len(net))>peak)&(a.close[:-1]<a.high[peak]),'below entry':a.low[:-1]<b,'daily':low<=-z['limit'],'actual':np.arange(len(net))==j-1})
 times=[];triggered=defaultdict(list)
 for name,m in events.items():
  offset=first(m)
  rec=dict(rule=name,detected='NOT TRIGGERED')
  if offset is not None:
   u=offset+1
   w=z.copy();h.close(w,a,u,name,False)
   later=m[u:]
   step=3 if name in ('I2','ST flip 3') or name.endswith('_3') else 5 if name in ('I3','ST flip 5') or name.endswith('_5') else 1
   rec.update(bar=a.times[offset],detected=a.times[u],execution=a.times[u],raw=a.open[u],sell=w['sell'],gross=(w['sell']-b)*a.q,net=w['net'],saved=w['net']-z['net'],minutes=j-u,after_exit=u>j,subsequent_clear=bool((~later[step-1::step]).any()))
   triggered[a.times[u]].append(name)
  times.append(rec)
 save('dec28_reversal_timeline',times)
 df=frames[a.idx,day,1].loc[day+' 09:16:00':day+' 15:21:00'].copy()
 for F in [3,5]:
  d=frames[a.idx,day,F]
  fields=['ST','dir','rsi','lower','mid','upper']
  for col in fields:df[col+str(F)]=d[col].reindex(df.index,method='pad')
 df['change']=df.close.diff()
 df['P'],df['R1'],df['S1']=K.traditional_pivots(raw[a.idx,'2026-12-24'])
 df['distance_S1']=df.close-df.S1;df['distance_R1']=df.close-df.R1
 df['completed']=pd.to_datetime(df.index);df['bar']=df.completed-M
 q=pd.read_csv(root/'candles/market_day_1minute_20261228.csv',low_memory=False)
 q=q[q.symbol==a.sym].set_index('timestamp').loc[df.bar.astype(str)]
 for col in ['open','high','low','close','volume']:df['option_'+col]=q[col].values
 df['triggered']=df.completed.map(lambda t:','.join(triggered[t]))
 for u in range(j):
  t=str(a.times[u+1]);df.loc[t,'gross']=(a.close[u]-b)*a.q
  df.loc[t,'liquidation']=net[u];df.loc[t,'max_profit']=max(high[:u+1]);df.loc[t,'max_loss']=min(low[:u+1]);df.loc[t,'giveback']=max(high[:u+1])-net[u]
  df.loc[t,'active']=','.join(n for n,m in masks.items() if m[u])
 save('dec28_minute_by_minute',df)
def evaluate(label,bp=25,entry=0,exitlag=0,early=0,subset=None,detail=False):
 name,rule=parents[label]
 book,_=y.replay('C',name,rule,r=bp/10000,l=entry,d=exitlag)
 assert len(book)<=25
 result=defaultdict(dict)
 for date,z in book.items():
  a=x.lookup['C',z['key']]
  masks,ev,threshold,amb,oa=signals(a,z)
  i=z['i'];end=z['j'];base=z['net']
  net,low,high=marks(a.key,i,z['rate'])
  peak=max(0,base,max(high[:end-i]))
  if detail:
   if date==day and label=='C11':forensic(a,z,masks,ev)
   checkpoints.append(dict(parent=label,day=date,symbol=a.sym,base=base,option_atr=oa,**features(a.key),**{'min'+str(n):net[n-1] if n<=end-i else None for n in [1,3,5,7,10,15,20,30]}))
  for key in subset or masks:
   o=first(masks[key]);candidate=i+o+1+early if o is not None else None
   changed=candidate is not None and candidate<end
   w=ag.fill(a,z,candidate,key) if changed else z
   j=w['j']
   later=max([base,*high[j-i:end-i]]) if changed else base
   limit=threshold.get(key)
   timing=a.times[i+o+1] if o is not None else None
   rec=dict(parent=label,variant=key,day=date,symbol=a.sym,entry=z['entry'],buy=z['buy'],exit=w['exit'],sell=w['sell'],raw=w['raw'],net=w['net'],base=base,peak=peak,delta=round(w['net']-base,2),changed=changed,reason=w['reason'],original=z['reason'],detected=timing,tie=candidate==end,
    ambiguous=(amb.get(key) is not None and amb[key]<j-i) or bool(z['ambiguous'] and not changed),
    missed=max(0,later-w['net']) if changed else 0,recovered=changed and later>max(0,w['net']),sacrificed=max(0,base-w['net']) if base>0 else 0,flip=base>0 and w['net']<=0,major_lost=base>=10000 and w['net']<10000,
    saved=end-j,threshold=limit,overshoot=max(0,-w['net']-limit) if changed and limit is not None else max(0,-w['net']-z['limit']) if w['reason']=='daily' else 0,
    gap=(a.close[j-1]-a.open[j])*a.q,slippage=w['slippage'],fees=w['fees'],debit=z['debit'])
   result[key][date]=(rec,np.r_[a.open[i:j]*a.q-z['debit'],w['net']])
   if detail:ledger.append(rec)
 return result
def metric(book,ds):
 rows=[book[d][0] for d in ds if d in book]
 p=np.array([z['net'] for z in rows]);b=np.array([z['base'] for z in rows])
 diff=p-b
 eq=[0.];equity=0
 for d in ds:
  if d in book:
   r,path=book[d]
   assert r['debit']<=100000+equity
   eq.extend(equity+path);equity+=r['net']
 dd=k.draw(np.array(eq))
 total=lambda key:sum(r[key] for r in rows)
 w=p[p>0];l=p[p<0]
 return dict(sessions=len(ds),trades=len(p),wins=len(w),losses=len(l),win_pct=100*len(w)/len(p) if len(p) else 0,net=p.sum(),avg=p.mean() if len(p) else 0,avg_loss=l.mean() if len(l) else 0,worst=min(p,default=0),dd=dd,recovery=p.sum()/dd if dd else None,
  delta=diff.sum(),prevented=diff[b<0].clip(min=0).sum(),sacrificed=-diff[b>0].clip(max=0).sum(),loss_net=diff[b<0].sum(),winner_net=diff[b>0].sum(),capture=100*p.sum()/total('peak') if total('peak') else 0,
  giveback=total('peak')-p.sum(),daily=sum(z['reason']=='daily' for z in rows),flips=total('flip'),major_lost=total('major_lost'),changed=total('changed'),premature=sum(z['changed'] and z['base']>z['net'] for z in rows)/max(1,len(rows)),overshoot=total('overshoot'),days5=sum(p>=5000),days10=sum(p>=10000),saved=total('saved'),ambiguous=total('ambiguous'),retained=100*(1-total('flip')/max(1,sum(b>0))))
def daily(book):
 return np.array([book[d][0]['net'] if d in book else 0. for d in days])
def scopes(book):
 z=[b[0] for b in book.values()]
 best=max(z,key=lambda r:r['delta'] if r['base']<0 else -1e8)['day']
 wins=sorted([r['day'] for r in z if r['net']>0],key=lambda d:-book[d][0]['net'])
 return dict(historical=days[:-1],Dec28=[day],combined=days,Nov=[d for d in days if d[5:7]=='11'],Dec=[d for d in days if d[5:7]=='12'],ex_save=[d for d in days if d!=best],ex_winner=[d for d in days if d not in wins[:1]],ex_three=[d for d in days if d not in wins[:3]])
def filter_entries(label,base):
 name,rule=parents[label]
 orig=x.sig
 for gate in [.05,.1,.15,.25,'two']:
  try:
   x.sig={key:[a for a in arr if not a.early and (features(a.key)['two'] if gate=='two' else features(a.key)['norm']>=gate)] for key,arr in orig.items() if key[0]=='C'}
   rows,_=y.replay('C',name,rule)
  finally:x.sig=orig
  for d in days:
   r=rows.get(d,{})
   z=base[d][0] if d in base else {}
   rejected=bool(z and (r.get('entry')!=z['entry'] or r.get('symbol')!=z['symbol']))
   filters.append(dict(parent=label,gate=gate,day=d,rejected=rejected,rejected_win=rejected and z['net']>0,rejected_loss=rejected and z['net']<0,profitable_replacement=rejected and r.get('net',0)>0,base=z.get('net',0),net=r.get('net',0),new=r.get('symbol')))
def bootstrap(label,key,book,base):
 rng=np.random.default_rng(611)
 diff=daily(book)-daily(base)
 for n in (1,3,5):
  ix=(rng.integers(len(days),size=(10000,math.ceil(len(days)/n),1))+np.arange(n))%len(days)
  val=diff[ix.reshape(10000,-1)[:,:len(days)]].sum(1)
  boot.append(dict(parent=label,variant=key,block=n,reps=len(val),p_positive=(val>0).mean(),lo=np.percentile(val,2.5),median=np.median(val),hi=np.percentile(val,97.5)))
def run():
 global out,ledger,checkpoints,filters,boot
 out=Path(sys.argv[1]);ledger=[];checkpoints=[];filters=[];boot=[]
 assert sha(out/'research_configuration.json')==(out/'registry.sha256').read_text()
 build();sources_init()
 allrows=[];summary=[];stress=[];pnl=[];picks=[]
 for label in parents:
  normal=evaluate(label,detail=True)
  base=normal['H0']
  filter_entries(label,base)
  full=evaluate(label,50,1,1,1)
  a0=metric(base,days)
  candidates=[];seen={}
  for key,book in normal.items():
   vals={}
   for scope,ds in scopes(book).items():
    r=dict(parent=label,variant=key,scope=scope,**metric(book,ds))
    vals[scope]=r;allrows.append(r)
   p=daily(book);sig=tuple(p)
   for d,val in zip(days,p):pnl.append(dict(parent=label,variant=key,day=d,net=val))
   row=vals['combined'].copy();w=metric(full[key],days)
   row.update(historical_delta=vals['historical']['delta'],stress=w['net'],stress_delta=w['delta'],dd_reduction=100*(1-row['dd']/a0['dd']),equivalent=seen.get(sig,''))
   seen.setdefault(sig,key)
   ok=row['dd_reduction']>=20 and row['net']>=.95*a0['net'] and row['worst']>a0['worst'] and row['retained']>=90 and row['historical_delta']>0 and w['net']>0
   row['screen']=ok
   summary.append(row)
   if key not in ('H0','ST0'):candidates.append((not ok,-(row['net'] if ok else row['historical_delta']),key))
  failed,_,pick=min(candidates)
  print(label,pick,failed,flush=True)
  picks.append(dict(parent=label,variant=pick,passed=not failed))
  bootstrap(label,pick,normal[pick],base)
  for bp in (10,25,50,75,100):
   for e,l,r in [(0,0,0)]+[q for n in (1,2) for q in [(n,0,0),(0,n,n),(0,0,n),(n,n,n)]]:
    sample=evaluate(label,bp,e,l,r,['H0',pick])
    for key,book in sample.items():
     z=metric(book,days)
     ref=metric(normal[key],days)
     stress.append(dict(parent=label,variant=key,bp=bp,entry_delay=e,exit_delay=l,early_delay=r,**z,net_retention=100*z['net']/ref['net'],wins_change=z['wins']-ref['wins'],loss_change=z['avg_loss']*z['losses']-ref['avg_loss']*ref['losses'],protected_change=z['delta']-ref['delta']))
  save('progress',summary)
 df=pd.DataFrame(ledger)
 save('trade_details',df);save('winning_trades_sacrificed',df[df.base>0]);save('losses_prevented',df[df.base<0])
 save('dec28_alternative_exits',df[df.day==day])
 save('early_checkpoints',checkpoints);save('marginal_breakout_analysis',filters)
 save('filter_summary',pd.DataFrame(filters).groupby(['parent','gate'],sort=False)[['rejected','rejected_win','rejected_loss','profitable_replacement','base','net']].sum().reset_index())
 save('daily_pnl_comparison',pnl);save('complete_leaderboard',summary);save('all_scopes',allrows)
 save('monthly_performance',[r for r in allrows if r['scope'] in ('Nov','Dec')])
 save('baseline_reconciliation',[r for r in allrows if r['variant']=='H0'])
 save('execution_stress_matrix',stress);save('paired_bootstrap_results',boot);save('selection',picks)
 save('exit_reason_analysis',df.groupby(['parent','variant','reason']).net.agg(['size','sum','mean']).reset_index())
 for prefix,n in [('ST','supertrend_timeframe_comparison'),('I','pivot_invalidation_results'),(('I5','I6'),'signal_candle_invalidation'),('M','multiple_confirmation_results'),('PA','price_action_reversal_results'),(('P','L'),'premium_stop_results'),('EP','early_profit_protection'),('TF','time_based_failure_results'),(('UA','OA'),'atr_protection_results'),('H','hybrid_portfolio_results')]:
  save(n,[r for r in summary if r['variant'].startswith(prefix) and not (prefix==('P','L') and r['variant'].startswith('PA'))])
 hashes=json.loads((out/'research_configuration.json').read_text(encoding='utf8'))['hashes']
 assert all(sha(Path(p))==s for p,s in hashes.items())
 write('preserved.txt',str(len(hashes))+' original files verified')


def chart(name,title,labels,curves,bars=False,markers=None):
 from html import escape
 colors=['#1164a0','#d05226','#00836e','#7649a3','#a67400']
 arr=np.array(list(curves.values()),float)
 lo=np.nanmin(arr);hi=np.nanmax(arr)
 if bars:lo=min(lo,0);hi=max(hi,0)
 span=max(hi-lo,.001)
 X=lambda i:100+840*(i+.5)/len(labels)
 Y=lambda p:365-260*(p-lo)/span
 svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 990 430" font-family="Arial" fill="#173352"><rect width="990" height="430" fill="white"/>']
 def label(a,b,s,size=13,anchor='start',c='#173352'):svg.append(f'<text x="{a}" y="{b}" font-size="{size}" text-anchor="{anchor}" fill="{c}">{escape(str(s))}</text>')
 label(22,32,title,22)
 for n in np.linspace(lo,hi,6):
  svg.append(f'<path d="M100 {Y(n)} H940" stroke="#e0e7ec"/>')
  label(90,Y(n)+4,f'{n:,.1f}',12,'end')
 for j,(key,vals) in enumerate(curves.items()):
  col=colors[j%len(colors)]
  label(100+j*185,61,key,14,c=col)
  pts=[]
  for i,n in enumerate(vals):
   if not np.isfinite(n):continue
   if bars:
    w=600/len(labels)/len(curves)
    svg.append(f'<rect x="{X(i)+(j-len(curves)/2)*w}" width="{w-1}" y="{min(Y(0),Y(n))}" height="{abs(Y(n)-Y(0))}" fill="{col}"><title>{n:,.2f}</title></rect>')
   else:pts.append(f'{X(i)},{Y(n)}')
  if pts:svg.append(f'<polyline points="{" ".join(pts)}" stroke="{col}" stroke-width="2.3" fill="none"/>')
 for i,s in enumerate(labels):
  if i%math.ceil(len(labels)/9)==0:label(X(i),395,s,12,'middle')
 for j,(i,s) in enumerate(markers or []):
  svg.append(f'<path d="M{X(i)} 100 V365" stroke="#59697c" stroke-dasharray="4 4"/>')
  label(X(i),82+14*(j%2),s,11,'middle')
 write(name+'.svg',''.join(svg)+'</svg>')
def charts(comp):
 m=read('dec28_minute_by_minute').iloc[4:90]
 labels=m.completed.str[11:16].tolist()
 for name,title,fields in [('underlying','NIFTY · completed minutes',['close','S1']),('option','25450 PE · premium and exit times',['option_close']),('unrealized','Open position · rupees',['liquidation','gross']),('supertrend','SuperTrend · 10,3',['close','ST','ST5']),('pivot','Points above S1',['distance_S1']),('rsi','Wilder RSI',['rsi','rsi5']),('ema','EMA reversals',['ema5','ema13','ema9','ema21'])]:
  mk=[(11,'09:31 S1'),(16,'09:36 high'),(59,'10:19 exit')]
  if name=='option':mk=[(11,'Pivot'),(16,'10%'),(50,'EP5'),(59,'Daily')]
  chart(name,title,labels,{n:m[n] for n in fields},markers=mk)
 labels=list(parents)
 for name,title,field in [('drawdown','Maximum MTM drawdown · rupees','dd'),('preservation','Original winners still profitable · %','retained')]:
  chart(name,title,labels,{'Parent':comp.iloc[::2][field],'Candidate':comp.iloc[1::2][field]},True)
 chart('tradeoffs','Losses avoided and profits given up · rupees',labels,{n:comp.iloc[1::2][n] for n in ['prevented','sacrificed']},True)
 daily=read('daily_pnl_comparison');stress=read('execution_stress_matrix')
 curves={};sensitivity={}
 for idx,r in comp.iterrows():
  s=daily[(daily.parent==r.parent)&(daily.variant==r.variant)]
  curves[r.parent+' '+r.variant]=s.net.cumsum()
  if idx%2:
   ss=stress[(stress.parent==r.parent)&(stress.variant==r.variant)&(stress.entry_delay==1)&(stress.exit_delay==1)]
   sensitivity[r.parent]=ss.delta
   chart('equity'+str(idx),'Cumulative net · '+r.parent,s.day.str[5:].tolist(),dict(list(curves.items())[-2:]))
 chart('execution','Paired delta · both legs delayed 1 minute',['10bp','25bp','50bp','75bp','100bp'],sensitivity)
def table(b,cols):
 cols=cols.split()
 def fmt(z):return f'{z:,.2f}' if isinstance(z,float) else str(z)
 return '\n'.join([' | '.join(cols),' | '.join(['---']*len(cols))]+[' | '.join(map(fmt,row)) for row in b[cols].values.tolist()])
def report():
 a=read('complete_leaderboard');pick=read('selection').set_index('parent').variant
 comp=pd.concat([a[(a.parent==p)&(a.variant==u)] for p in parents for u in ['H0',pick[p]]],ignore_index=True)
 save('comparison',comp);charts(comp)
 cp=read('early_checkpoints')
 save('winner_loser_checkpoint_means',cp.groupby(['parent',cp.base.gt(0).rename('winner')]).mean(numeric_only=True).reset_index())
 t=read('dec28_reversal_timeline').set_index('rule')
 t.detected=t.detected.str.slice(11,16);t.execution=t.execution.str.slice(11,16)
 select=t.loc['I1 M5_1 M2_3 I3 I6 P10 P15 P20 EP1 EP5 ST1 ST2 daily ST flip 5'.replace('ST flip 5','').split()+['ST flip 5']].reset_index()
 df=read('trade_details')
 df['classification']=np.select([~df.changed,df.recovered,df.net>=df.base],['unchanged','recovered after exit','exit helped or tied'],default='partial recovery')
 save('winning_trades_sacrificed',df[df.base>0])
 z=df[df.day==day].copy()
 z['loss_prevented']=z.delta
 save('dec28_alternative_exits',z)
 hist=df[(df.day!=day)&(df.variant.isin(['I1','I6','ST1','ST2','ST9','M2_1','M2_3','M2_5','UA1.5','EP5']))]
 save('historical_discrimination',hist.assign(loser=hist.base<0).groupby(['parent','variant','loser']).agg(total=('day','size'),triggered=('changed','sum'),paired=('delta','sum'),flips=('flip','sum')).reset_index())
 checks=read('marginal_breakout_analysis')
 assert not checks[checks.day==day].new.notna().any()
 write('data_quality_report.md',"""# Data and implementation
See dec28_data_integrity_audit.md for contract checks. Minute OHLC and volume cannot establish intraminute sequence, synchronized spot, depth or actual fills. No forward filling of quotes. Only the latest completed higher-timeframe indicator is carried for display. The last row labelled 15:20 closes at 15:21 and is display-only. Prices in diagnostic timelines after actual exit are counterfactual. A timestamp in the bar column is the start, not the confirmation. For crossing events subsequent_clear means the event predicate stopped firing, not necessarily a new opposite crossover. Running highs and lows include costs. Open-mark drawdown uses premium opens less entry debit, then realized net. Peak capture divides portfolio net by the sum of nonnegative parent highs after liquidation costs. Peaks are diagnostic only.
 
December 14 and 21 restart indicator blocks as in corrected C. Missing intervening dates are not zero returns. The 36 of 72 parent observations lacking 14 contiguous pre-entry option minutes kept the parent exit for option ATR. No synthetic prices. Alternative signal thresholds are monitored at minute end with next open fills, including gaps. New locks start on the next bar. Ambiguity flags include activation and potential stop within one candle. Baseline protections follow frozen source. The option return below entry is based on the low. A level re-crossing is not the same as momentum. SAR uses 0.02 increments to 0.20, initialized long. EMA starts at first block close. The late crossing of the one-minute lower band follows an already-inside reading at entry.
 
Each scenario replays restricted C entries with independent ₹100,000 and validates available equity at each candidate debit. Same-day SENSEX options excluded. Original exits win ties. Isolated exit delay affects all exits, early-only affects additional exits alone. Exclusions remove the best loss-saving day or the variant's top one or three winners. Recovery factor is net over MTM drawdown. The equivalence column groups identical daily P&L without equating code. Phase 2 fixed stops, Phase 6 and 6.5 locks and Phase 6.11 AGPro overlap. ST5 and ST8 duplicate ST1 and ST2. H3–5 repeat confirmation rules. H0 and ST0 are controls. No additional independent observations arise from these copies.""")
 write('paper_forward_recommendation.md',"""# Paper observation only
Retain all four originals. Compare frozen C11 with and without an added five-minute 7,2 reversal in an independent shadow ledger. Record C11 S3 as a correlated secondary comparison. Keep both original exits and daily controls. Log the ATR diagnostic for T10 V2 and P6-R separately. Record quote timestamps, spread, depth, rejected orders in simulation, fees and latency. Evaluate prospective paired sessions and winner retention without retuning. No deployment or configuration change.""")
 write('KINGMAKER_PHASE6_11_FINAL_REPORT.md',"""# KINGMAKER 6.11 · Reversal audit through 28 December 2026

**Retain the originals.** Among 202 labels per parent none met all prespecified tests. The strongest drawdown result for C11 came from adding a more sensitive five-minute 7,2 SuperTrend (ST9). It did nothing on December 28. The fixed 1.5 ATR rule (UA1.5) preserved every normal winner and cut that loss but lost its incremental advantage under delay.

## What happened

The 09:25–09:29 signal closed 0.3667 points below S1, just 0.0141 ATR. The next minute opened above S1 and closed at 25,179.10. The first completed warning was 09:31, two-of-four again at 09:32. At 09:36 the 09:35 bar closed at 25,221.75 above the signal high, with RSI through 50 and EMA5 above EMA13. These warnings were temporary. NIFTY later traded below support again. The put reached 261.30 in the 10:06 bar, recognizable as the final peak only in hindsight. Its 8.92% gain armed neither Rule D nor any existing lock. At 10:18 the put fell as low as 154.95. The modeled daily stop filled at the 10:19 open with costs, overshooting by 864.47. The original 49-minute hold followed the code.

First standalone triggers below use the next bar open, which shares the completed candle's end timestamp. The last row is after the position closed. Saved is the signed change in rupees. I1 is the pivot, M5_1 repeated two-of-four, M2_3 three-minute two-of-four, I3 five-minute pivot and I6 signal high. EP1 protects entry after +5%, EP5 locks +2% after +7.5%.

"""+table(select,'rule detected execution sell net saved minutes')+"""

## SuperTrend verdict

All 45,194 archived bars including warm-up matched the independent calculation for timing, direction and line. Underlying HL2 ± 3 × ATR(10), seeded with the first ten true ranges' mean and updated by Wilder smoothing. Initialize bullish +1 on lower band, bearish −1 on upper. Ratchet upper down and lower up unless the prior close broke the respective band. Strict current close across the preceding final band flips direction. The original checks each completed five-minute bar with no extra wait. Its first bullish flip was 10:20, after daily execution. No missed earlier flip, blocking condition or extra bar found. RSI uses Wilder 14, bands use 20 closes and two population deviations. The entry retains the original RSI 55/45, pivot, band and SuperTrend tests. No option-based SuperTrend.

## Combined results

H0 is the original. Each alternate is a failed-screen diagnostic selected by historical net improvement. Stress uses 0.50% per side plus one minute on both legs. DD is peak-to-trough intraday drawdown. Prevented and sacrificed count gross favorable and adverse changes on separate losing and winning subsets. Other changes can affect the net.

"""+table(comp,'parent variant trades wins losses win_pct net avg dd worst prevented sacrificed capture daily stress recovery')+"""

## Where the gains came from

C11 ST9 flipped two losses into wins on November 16–17. It turned the December 24 winner into a loss and improved one other winner. Net improved in November but deteriorated in December. Both C11 variants retained over 90% of winners and lost no ₹10k winner under ST9. Their worst loss stayed unchanged. On C11, one-minute ST1, three-minute ST2, one-minute pivot I1 and two-of-four M2_1 all reduced net. Faster sampling alone did not reliably distinguish temporary pullbacks from failures. The ATR comparison repeats the AGPro result. Entry filters would all have removed December 28 without replacement and are post hoc. See filter_summary.csv and marginal_breakout_analysis.csv for replacements.

"""+table(a[(a.parent=='C11')&a.variant.isin(['ST1','ST2','ST9','I1','I3','I6','M2_1','M2_3','M2_5','EP5','UA1.5'])],'variant net dd historical_delta prevented sacrificed flips stress_delta')+"""

## Uncertainty

The 25 sessions include only 18 active days and highly correlated trades. All are development data for the new rules. December 28 motivated these ideas. No independent advantage is established. Circular paired bootstrap intervals below are conditional on selection, with 10,000 samples per length and no multiplicity adjustment. Zero is inside every ST9 interval. A positive share is a resampling frequency, not a future success probability.

"""+table(read('paired_bootstrap_results'),'parent variant block p_positive lo median hi')+"""

See research_configuration.json for the frozen definitions, all_scopes.csv for exclusions, execution_stress_matrix.csv for isolated delays and data_quality_report.md for assumptions. Use paper_forward_recommendation.md for the independent comparison.

## Charts

"""+'\n\n'.join('!['+p.stem+']('+p.name+')' for p in sorted(out.glob('*.svg'))))
if __name__=='__main__':
 if '--report' in sys.argv:out=Path(sys.argv[1])
 else:run()
 report()
def event_checks():
 b=read('dec28_minute_by_minute')
 m=b[(b.bar>=day+' 09:30:00')&(b.completed<=day+' 15:20:00')]
 sig=b.high.iloc[10:15].max()
 states={'pivot wick':m.high>m.S1,'I1':m.close>m.S1,'I3':(m.close>m.S1).where(m.m%5==0),'I6':m.close>sig,'I5':m.high>sig,'I7':m.close>m.lower,'band cross':m.close>m.lower,'5m back inside':(m.close>m.lower5).where(m.m%5==0),
 'RSI recovery':b.rsi.diff().loc[m.index]>0,'RSI45':m.rsi>45,'I8':m.rsi>50,'I9':m.rsi>55,'EMA5/13':m.ema5>m.ema13,'EMA9/21':m.ema9>m.ema21,'SAR':m.close>m.sar,'ST flip 1':m.dir>0,'ST flip 3':m.dir3>0,'ST flip 5':m.dir5>0,'higher low':m.lo>m.loprev,'higher high':m.hi>m.hiprev,'structure':m.close>m.hi.shift(),'PA1':m.close>m.open,'below entry':m.option_low<239.90}
 for p in [5,10,15,20]:states['P'+str(p)]=m.option_low<=239.90*(1-p/100)
 t=read('dec28_reversal_timeline').set_index('rule')
 rows=[]
 for key,state in states.items():
  name=key
  if key=='5m back inside':
   tm=m[state==True].completed.iloc[0]
   row=t[(t.detected==tm)].iloc[0].to_dict()
  else:row=t.loc[key].to_dict()
  after=m[(m.completed>row['detected'])&(state==False)]
  rows.append(dict(event=name,**row,reversed_at=after.completed.iloc[0] if len(after) else 'not observed'))
 for key in ['peak hindsight','retreat hindsight','daily','actual']:rows.append(dict(event=key,**t.loc[key].to_dict(),reversed_at='not applicable'))
 save('dec28_event_review',pd.DataFrame(rows).sort_values('detected'))
 comparison=read('comparison')
 write('commands.txt',"""From the project root in PowerShell
.\\.venv\\Scripts\\python.exe -B kingmaker_phase6_11_reversal_research.py --freeze
# Use the new run path printed above for a fresh replay
$env:REV_RUN='"""+str(out)+"""'
.\\.venv\\Scripts\\python.exe -B kingmaker_phase6_11_reversal_research.py $env:REV_RUN
.\\.venv\\Scripts\\python.exe -B test_kingmaker_phase6_11_reversal_research.py -v
""")
 with (out/'KINGMAKER_PHASE6_11_FINAL_REPORT.md').open('a',encoding='utf8') as file:
  file.write(f"""
## Timing and interpretation

At the fill minute open the index was already above S1. The 09:30 bar ended only 0.0833 points above S1. Price was already inside the one-minute lower band before entry, so M2 counted two states but just one fresh warning. The original signal high was {sig:,.2f}. Two consecutive closes are observable by 09:32. The stronger 09:36 warning combines a confirmed break of that high, an RSI cross and a moving-average crossover. None of those facts guarantees a sustained reversal. See dec28_event_review.csv for the first subsequent opposite readings and the five-minute band return.

EP5's favorable 10:10 fill depended on a rebound at the next open. A 2% floor cannot guarantee that price. For C11 it sacrificed roughly ₹104,796 of winner profits and flipped four wins. UA1.5 helped three of the five earlier C11 losses without changing winners. ST9 helped four and sacrificed one winner. Repeated M2 readings were particularly expensive. All tests use the same underlying sample. See automated_test_results.txt for the executed checks and preserved.txt for the hash count.
""")
if __name__=='__main__':event_checks()
