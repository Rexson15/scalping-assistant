import sys,copy,collections,zipfile
from pathlib import Path
out=Path('data/strike35_20261230_164020');out.mkdir(exist_ok=True)
args=sys.argv[1:];sys.argv[1:]=[str(out),'library']
import kingmaker_phase7_4_h8 as r
from kingmaker_phase7_4_h8 import h,x,k,b,u,a,M,np,pd,days
r.setup()
@r.lru_cache(None)
def chain(folder,side):
 return {o['strike_price']:o for o in b.contracts(folder) if o['instrument_type']==side}
def contract(s,distance):
 opts=chain(s.folder,s.side);atm=min(opts,key=lambda n:(abs(n-s.spot),n))
 target=atm+s.sign*distance
 return atm,opts.get(target)
def source(path):
 return next((q for q in [path]+[root/'supplement'/path.relative_to(u.base) for root in [h.old,h.p.old,r.old,out]] if q.exists()),None)
if 'check' in args:
 for offset in [150,200,-150,-200]:
  files=set();miss=collections.Counter()
  for d,g in r.events.items():
   for m,sec,idx,key,s,rr in g:
    if sec and 'D6' not in rr:continue
    atm,o=contract(s,offset)
    if o:files.add(h.pathof(s,o))
    else:miss[idx]+=1
  print(offset,miss,len(files),sum(not source(q) for q in files))


offsets=[int(i) for i in args if i.lstrip('-').isdigit()]
def actual(idx,off):return off if idx=='NIFTY' else int(np.sign(off))*200
if 'fetch' in args:
 from concurrent.futures import ThreadPoolExecutor
 todo=set()
 for d,g in r.events.items():
  for m,sec,idx,key,s,rr in g:
   if sec and 'D6' not in rr:continue
   for off in offsets:
    atm,o=contract(s,actual(idx,off));path=h.pathof(s,o)
    if not source(path):todo.add(path)
 def fetch(path):
  target=out/'supplement'/path.relative_to(u.base)
  first,last,expiry=path.parent.name.split('_')
  sym=path.name.split('.')[0]
  if expiry>str(u.END):
   sym+='%7C'+'-'.join(expiry.split('-')[::-1])
   u.cache(target,lambda:u.get(f'v2/expired-instruments/historical-candle/{sym}/1minute/{last}/{first}')['candles'])
  else:u.grab((0,target,sym))
 print('fetch',len(todo))
 with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,sorted(todo)))
 print('complete')

@r.lru_cache(None)
def option(key,off):
 s=copy.copy(x.lookup['C',key]);atm,o=contract(s,off)
 path=source(h.pathof(s,o));assert path
 px=b.original_series(path);arr=np.array([px.get(str(t)[:16],[np.nan]*5) for t in [s.t-M]+s.times],float)
 s.key=key+' @'+str(off);s.sym=o['trading_symbol'];s.strike=o['strike_price'];s.atm=atm;s.q=2*o['lot_size'];s.tick=o['tick_size']/100
 assert o['expiry']==s.expiry and s.strike==atm+s.sign*off
 s.open,s.high,s.low,s.close,s.volume=arr[1:].T;s.volprev=arr[:-1,4]
 x.lookup['C',s.key]=s
 return s
def run(n,off,bp=25,delay=0):
 t=[];cash=100000;bad=[]
 for d,g in r.events.items():
  last=-1;day=0;num=0
  for m,sec,idx,key,base,rr in g:
   if m<=last or (sec and (not num or n=='T10' or 'D6' not in rr)):continue
   i=delay;last=m+i;s=option(key,actual(idx,off));lot=s.q//2;budget=min(cash,35000)
   reason=''
   if not np.isfinite(s.open[i]) or s.open[i]<=0 or not np.isfinite(s.volprev[i]):reason='missing'
   else:
    buy=a.h.price(s.open[i],bp/10000,True,s.tick)
    lots=int(budget//(lot*buy))
    while lots and buy*lot*lots+a.g.fee(idx,buy,lot*lots,True)>budget:lots-=1
    affordable=lots;lots=min(lots,int(s.volprev[i]//lot))
    if lots<1:reason='volume' if affordable else 'cash'
    else:
     test=copy.copy(s);test.q=lots*lot
     reason=u.original(test,i,budget,bp/10000)
   if reason:
    bad.append(dict(key=key,reason=reason));continue
   parent='BE20' if sec and n=='X20' else 'T10'
   z=b.execute(s.key,i,parent,False,999,bp,delay,lots,round(k.limit(d)+day,2))
   assert all(np.all(np.isfinite(v[i:z['j']+1])&(v[i:z['j']+1]>0)) for v in [s.open,s.high,s.low,s.close]),s.key
   assert z['quantity']==lots*lot and z['debit']<=budget and z['entry']<z['exit'] and (not t or z['entry']>t[-1]['exit'])
   assert abs(z['net']-((z['sell']-z['buy'])*z['quantity']-z['fees']))<.02
   num+=1;day+=z['net'];cash+=z['net'];last=m+z['j']
   t.append(dict(z,number=num,lots=lots,atm=s.atm,strike=s.strike,affordable=affordable,day_net=day,balance=cash,source='D6' if sec else 'D0'))
   if num==2 or day<=-k.limit(d) or z['reason']=='daily':break
 return t,bad
if 'run' in args:
 summary=[];ledger=[];daily=pd.DataFrame(index=days);daily.index.name='day';rejections=[]
 for off in offsets:
  for n in ['T10','H8','X20']:
   book=n+('_OTM' if off>0 else '_ITM')+str(abs(off))
   t,bad=run(n,off);z,y,c=b.metrics(t,t,len(bad));daily[book]=y;g=pd.DataFrame(t)
   ledger.extend(dict(w,book=book) for w in t);rejections.extend(dict(w,book=book) for w in bad)
   stressed,failed=run(n,off,50,1)
   row=dict(book=book,net=z['net'],dd=z['dd'],trades=len(t),active=sum(c>0),wins=sum(y>0),avg_lots=g.lots.mean(),maxlots=g.lots.max(),avg_cost=g.debit.mean(),worst=y.min(),min_close=z['minimum'],stress=sum(w['net'] for w in stressed),warnings=g.warn.sum(),rejected=len(bad),missing=sum(w['reason']=='missing' for w in bad),second=g[g.number==2].net.sum())
   summary.append(row);print(book,round(z['net']),round(z['dd']),len(bad))
 for name,df in [('summary',pd.DataFrame(summary)),('daily',daily),('monthly',daily.groupby(daily.index.str[:7]).sum()),('trades',pd.DataFrame(ledger)),('rejections',pd.DataFrame(rejections))]:
  df.to_csv(out/(name+'.csv'),index=name in ['daily','monthly'],float_format='%.2f')
 with zipfile.ZipFile(out/'results.zip','w',zipfile.ZIP_DEFLATED) as f:
  for path in [*out.glob('*.csv'),Path(__file__)]:f.write(path,path.name)


