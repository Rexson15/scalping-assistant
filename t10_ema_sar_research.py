"""Offline overlays on frozen Phase 6.8 T10. No changes to parent files."""
import kingmaker_phase6_8_pivot_research as k
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from collections import defaultdict
k.out=Path('data/kingmaker_phase6_8_20261227_131355_915189')
out=k.root/k.b.f.localnow().strftime('t10_ema_sar_%Y%m%d_%H%M%S')
modes={'Original':('',''),'EMA filter':('E',''),'SAR filter':('S',''),'Both filters':('ES',''),'EMA exit':('','E'),'SAR exit':('','S'),'Either exit':('','ES'),'EMA filter + SAR exit':('E','S'),'SAR filter + EMA exit':('S','E'),'Both filters + either exit':('ES','ES')}
def sar(high,low,close):
    # Seed direction from two closes. Clamp rising/falling dots to two preceding bars.
    dots=[np.nan];bull=close[1]>=close[0]
    dot=min(low[:2]) if bull else max(high[:2])
    extreme=max(high[:2]) if bull else min(low[:2])
    accel=.02
    dots.append(dot)
    for j in range(2,len(close)):
        candidate=dot+accel*(extreme-dot)
        dot=min(candidate,*low[j-2:j]) if bull else max(candidate,*high[j-2:j])
        if (low[j]<=dot if bull else high[j]>=dot):
            dot=max(extreme,high[j]) if bull else min(extreme,low[j])
            bull=not bull
            accel=.02
            extreme=high[j] if bull else low[j]
        elif (high[j]>extreme if bull else low[j]<extreme):
            extreme=high[j] if bull else low[j]
            accel=min(.2,accel+.02)
        dots.append(dot)
    return dots
def signals():
    x=k.read('session_coverage')
    raw=defaultdict(list)
    for z in x[x.cohort=='A'].itertuples():
        root=k.v.v.LEGACY_CANDLES if z.day<'2026-12-21' else k.v.v.RECENT_CANDLES
        with (root/z.source).open(encoding='utf-8-sig') as f:
            for row in k.csv.DictReader(f):
                if row['option_type']=='INDEX' and row['index']==z.index and row['timestamp'][:10]==z.day:raw[z.index,z.day].append(row)
    with (k.root/'candles/historical_1minute_20261209.csv').open(encoding='utf-8-sig') as f:
        for row in k.csv.DictReader(f):
            d=row['timestamp'][:10]
            if row['option_type']=='INDEX' and d<'2026-11-16' and d!='2026-11-05' and datetime.fromisoformat(d).weekday()<5:raw[row['index'],d].append(row)
    result={}
    for (c,idx),df in x.groupby(['cohort','index']):
        groups=df.sort_values('day')
        for _,group in groups.groupby((groups.prior_bars==0).cumsum()):
            dates=group.day.tolist()
            if c=='C' and dates[0]=='2026-11-05':
                dates=sorted(d for i,d in raw if i==idx and d<'2026-11-16')+[d for d in dates if d>='2026-11-16']
            bars=[]
            for d in dates:
                if d in group.day.values:assert len(bars)==group[group.day==d].prior_bars.iloc[0],(c,idx,d,len(bars))
                bars+=k.v.k.aggregate_bars(raw[idx,d],5)
            high,low,close=([float(b[s]) for b in bars] for s in ('high','low','close'))
            dots=sar(high,low,close)
            assert dots[1:60]==sar(high[:60],low[:60],close[:60])[1:]
            fast,slow=[k.v.p._ema(close,n) for n in (9,21)]
            for i in range(20,len(bars)):
                t=k.v.stamp(bars[i]['timestamp'])
                result[c,idx,t]=(close[i],fast[i]-slow[i],close[i]-dots[i])
    return result
def run(c,label,r,lag):
    filt,exit_rule=modes[label]
    rows={};cash=100000
    for day in k.days[c]:
        pending=None
        for a in k.sig[c,day]:
            if not a.hit['V0'] or (pending and a.t<=pending):continue
            if a.idx=='SENSEX' and a.expiry[:10]==day:continue
            def state(m):
                px,e,s=signals_by_bar[c,a.idx,a.t+m*k.M]
                if not m:assert abs(px-a.info['spot'])<.0001
                return {'E':e*a.sign,'S':s*a.sign}
            start=state(0)
            if any(start[q]<=0 for q in filt):continue
            pending=a.t+lag*k.M
            src,why=k.trade(c,a.key,'T10',r,lag,'mixed')
            if why or src['debit']>cash:continue
            z=src.copy()
            z['early']=''
            if exit_rule:
                for m in range(5,src['j']-lag,5):
                    before,now=state(m-5),state(m)
                    flipped=[q for q in exit_rule if before[q]>=0 and now[q]<0]
                    if flipped:
                        z['early']=''.join(flipped)
                        k.h.close(z,a,m+lag,'indicator flip',False)
                        z.update(gross=(z['sell']-z['buy'])*a.q,fees=z['entryfee']+z['exitfee'],slippage=((z['buy']-a.open[lag])+(z['raw']-z['sell']))*a.q,overshoot=max(0,-z['net']-z['limit']),breach=None)
                        break
            rows[day]=z
            cash+=z['net']
            break
    return rows
if __name__=='__main__':
    k.load()
    out.mkdir()
    print(out,flush=True)
    signals_by_bar=signals()
    stats=[];days=[]
    base=k.read('execution_stress_matrix').query("strategy=='T10' and variant=='V0'")
    for c,D in k.days.items():
        for r in k.rates:
            for lag in range(3):
                for label in modes:
                    rows=run(c,label,r,lag)
                    m=k.metrics(c,rows,D)
                    if label=='Original':
                        ref=base[(base.cohort==c)&(base.rate==r)&(base.delay==lag)].iloc[0]
                        assert abs(m['net']-ref.net)<.005 and abs(m['mtm_dd']-ref.mtm_dd)<.005
                        orig=rows
                    stats.append(dict(sample=c,rule=label,rate=r,delay=lag,delta=m['net']-sum(z['net'] for z in orig.values()),early=sum(bool(z['early']) for z in rows.values()),**m))
                    if r==.0025 and lag==0:
                        for d in D:
                            z=rows.get(d,{})
                            days.append(dict(sample=c,rule=label,**k.compare(orig,rows,d),early=z.get('early'),reason=z.get('reason')))
    s=pd.DataFrame(stats).round(5)
    s.to_csv(out/'stress.csv',index=False)
    pd.DataFrame(days).to_csv(out/'daily.csv',index=False,float_format='%.2f')
    t=s[(s.rate==.0025)&(s.delay==0)].copy()
    t.to_csv(out/'summary.csv',index=False)
    print(t['sample rule trades wins net mtm_dd early days2 days3'.split()].to_string(index=False))
