import upstox_six as u
from upstox_six import a,k,m,x,pd,groupby,M,np
from functools import lru_cache
from copy import copy
pool=u.setup()
u.calls=0;u.audit=[]
m.groups={d:[(j,list(gr)) for j,gr in groupby(sorted(pool[d],key=lambda s:(s.t,s.idx)),lambda s:s.start)] for d in a.days}
orig=pd.read_csv(u.out/'reentry_daily.csv').set_index('day')
daily=orig.copy();summary=[];trades=[]
def size(s,i,cash,rate):
 u.hydrate(s)
 lot=s.q//2
 price=a.h.price(s.open[i],rate,True,s.tick)
 budget=min(100000,cash)
 lots=int(budget//(price*lot)) if budget>0 else 0
 def cost(n):return n*lot*price+a.g.fee(s.idx,price,n*lot,True)
 while lots and cost(lots)>budget:lots-=1
 assert cost(lots+1)>budget
 if lots==0:return 0,'cash'
 if not np.isfinite(s.volprev[i]):return 0,'volume'
 lots=min(lots,int(s.volprev[i]//lot))
 if lots<1:return 0,'volume'
 v=copy(s);v.q=lot*lots
 return lots,u.original(v,i,budget,rate)
x.fill_ok=lambda s,i,cash,r:size(s,i,cash,r)[1]
@lru_cache(None)
def order(key,i,name,br,sr,l):
 s=x.lookup['C',key]
 old=copy(s);old.q=2*lot
 z=a.h.order(old,dict(x.b.parents[name],lots=lots),i,l,br,sr,False,'',False)
 assert z['quantity']==s.q
 k.stop(s,z,k.limit(s.day)+pnl,l)
 return z
a.parent_trade=order
for n,code in [('T10','T10'),('P6-R','P6-R'),('V11','C2'),('P3','C5')]:
 sel,st,w,wait,check,parent=a.spec[code]
 cash=100000;top=dd=0;profits=[];bad=0;rows=[]
 for d in a.days:
  count=pnl=0;last=-1
  for j,group in m.groups[d]:
   if j<=last:continue
   choices=a.priority(group,sel,cash,.0025)
   if check:choices=[s for s in choices if a.valid(s.sign,a.observation(s,0,0)[0],s.pivot)]
   if not choices:continue
   s=choices[0];lots,why=size(s,wait,cash,.0025)
   if why:bad+=int(why=='cash');continue
   assert not s.gaps
   lot=s.q//2;s.q=lot*lots
   order.cache_clear();a.execute.cache_clear()
   try:z=a.execute(s.key,wait,parent,st,w,.0025,.0025,0,0,0)
   finally:s.q=lot*2
   assert z['quantity']==lots*lot and z['debit']<=min(100000,cash) and z['entry']<z['exit']
   assert abs((z['sell']-z['buy'])*lots*lot-z['fees']-z['net'])<.011
   last=j+int((z['exit']-s.t)/M)
   dd=max(dd,top-(cash-100000)-z['path_lo'],z['local_dd']);top=max(top,cash-100000+z['path_hi'])
   cash+=z['net'];pnl+=z['net'];count+=1
   rows.append(dict(strategy=n,number=count,lots=lots,index=s.idx,day_net=pnl,balance=cash,**z))
   if count==2 or z['reason']=='daily' or pnl<=-k.limit(d):break
  profits.append(pnl)
 trades.extend(rows);t=pd.DataFrame(rows);daily[n+'_max']=profits
 summary.append(dict(strategy=n,original=orig[n+'_two'].sum(),net=sum(profits),ending=cash,trades=len(t),active=t.day.nunique(),avg_lots=t.lots.mean(),min_lots=t.lots.min(),max_lots=t.lots.max(),max_debit=t.debit.max(),dd=dd,worst=min(profits),cash_rejections=bad,last=t.day.max(),volume_flags=((t.entry_volume<t.quantity)|(t.exit_volume<t.quantity)).sum()))
 print(summary[-1],flush=True)
daily.to_csv(u.out/'maxlots_daily.csv');pd.DataFrame(trades).to_csv(u.out/'maxlots_trades.csv',index=False);pd.DataFrame(summary).to_csv(u.out/'maxlots_summary.csv',index=False)
