import upstox_six as u
from upstox_six import a,k,m,x,pd,groupby,M
pool=u.setup()
u.audit=[];u.calls=0;x.fill_ok=u.fill
m.groups={d:[(t,list(gr)) for t,gr in groupby(sorted(pool[d],key=lambda s:(s.t,s.idx)),lambda s:s.start)] for d in a.days}
base=pd.read_csv(u.out/'daily.csv').set_index('day')
limit=k.limit
rows=[];summary=[];daily=base.copy()
codes={'V11':'C2','P3':'C5','T10':'T10','P6-R':'P6-R'}
for name,code in codes.items():
 b=a.replay(code)[0]
 assert all(abs(m.val(b,d)-base.at[d,name])<.001 for d in a.days)
for name,code in codes.items():
 sel,st,w,wait,check,parent=a.spec[code]
 cash=100000;top=dd=0;profits=[];second=[];bad=0
 for d in a.days:
  pnl=0;count=0;last=-1
  for j,group in m.groups[d]:
   if j<=last:continue
   order=a.priority(group,sel,cash,.0025)
   if check:order=[s for s in order if a.valid(s.sign,a.observation(s,0,0)[0],s.pivot)]
   if not order:continue
   s=order[0];why=x.fill_ok(s,wait,cash,.0025)
   if why:bad+=int(why=='cash');continue
   k.limit=lambda day:limit(day)+pnl
   a.parent_trade.cache_clear();a.execute.cache_clear()
   try:z=a.execute(s.key,wait,parent,st,w,.0025,.0025,0,0,0)
   finally:k.limit=limit
   assert z['debit']<=cash and z['entry']<z['exit'] and not s.gaps
   assert abs((z['sell']-z['buy'])*s.q-z['fees']-z['net'])<.011
   last=j+int((z['exit']-s.t)/M)
   dd=max(dd,top-(cash-100000)-z['path_lo'],z['local_dd']);top=max(top,cash-100000+z['path_hi'])
   cash+=z['net'];pnl+=z['net'];count+=1
   rows.append(dict(strategy=name,number=count,index=s.idx,signal=s.t,day_net=pnl,**z))
   if count==2:second.append(z['net']);break
   if z['reason']=='daily' or pnl<=-limit(d):break
  profits.append(pnl)
 daily[name+'_two']=profits
 summary.append(dict(strategy=name,original=base[name].sum(),net=sum(profits),change=sum(profits)-base[name].sum(),trades=sum(r['strategy']==name for r in rows),seconds=len(second),wins2=sum(v>0 for v in second),net2=sum(second),dd=dd,worst=min(profits),cash_rejected=bad))
 print(summary[-1],flush=True)
daily.to_csv(u.out/'reentry_daily.csv');pd.DataFrame(rows).to_csv(u.out/'reentry_trades.csv',index=False);pd.DataFrame(summary).to_csv(u.out/'reentry_summary.csv',index=False)
