"""Phase 4 research. No broker orders. Run with Python 3.11 and pandas."""
import argparse, json, math, time, hashlib, os
from pathlib import Path
from datetime import datetime,date,timedelta,timezone
from collections import defaultdict
import numpy as np
import pandas as pd
import kingmaker_phase3_risk_research as p
v=p.v
D=p.DATA
P3=D/'kingmaker_phase3_risk_20261226_003105'
PRIOR=json.loads((P3/'validation_manifest.json').read_text())
CASH=PRIOR['capital']
M=p.MIN
IST=timezone(timedelta(hours=5,minutes=30))
P={k:dict(PRIOR['rules'][key]) for k,key in zip(['P1','P2','P3','P4'],[p.A,p.B,'V2_stop_6000','P2_C_5000'])}
P['P5']=dict(P['P3'],mode='C',limit=5000)
RULES={
'A':'After prior or current completed option high >= 1.20 buy, adverse 5m close beyond latest 5-bar swing confirmed with two right bars.',
'B':'Same 20% latch, ADX14 declining three consecutive 5m bars and adverse DI14 dominance.',
'C':'Same 20% latch, completed option close <= 90% running high and adverse 5m close relative to EMA20.',
'D':'After high >= 1.40 buy, five completed minutes without matching earlier high and last option close below prior 5m close.',
'E':'P5. V2 plus 6000 gross protective stop plus daily 10000/5000 giveback latch.'}
NAMES=[*P,*'ABCD']
def manifest():
    return dict(version='Phase4.1',source=p.digest(Path(__file__)),dependencies=p.freeze()['sources'],
        parameters=P,experiments=RULES,capital=CASH,lots=2,entry=v.parent,supertrend=PRIOR['supertrend'],
        rules='A-D supplement original reversal and 15:20 cutoff. Check on completed 5m boundaries, execute next option open, reset on exit. Wilder-style EWM alpha 1/14. E resets daily.',
        execution='Phase 2 fees, adverse 0.25% each side. Forward bid/ask walk, depth limited, <=2 seconds stale. Independent daily accounts.',
        cutoff='2026-12-26',start=datetime.now(IST).isoformat(),checkpoints=[25,50,75,100])
def prepare():
    d=v.audit()
    a,g=v.inputs(d)
    return ((a,d[0],d[3],g,{i+' '+str(t):o['strike'] for _,i,t,_,o,_,_ in d[1]}),
        d[2],{(i,str(t)):c for _,i,t,_,o,c,_ in d[1]})
def save(name,x):
    pd.DataFrame(x).to_csv(OUT/(name+'.csv'),index=False,float_format='%.6f')
def net(z,raw):
    px=v.sell(raw,.0025)
    return (px-z['buy'])*z['quantity']-z['entryfee']-v.fee(z['index'],px,z['quantity'],False)
def enrich(x,s):
    x=x.copy()
    h,l,c,o=x.high,x.low,x.close,x.open
    for n in [5,9,21,50]: x[f'ema{n}']=c.ewm(span=n,adjust=False,min_periods=n).mean()
    x['ema_slope']=x.ema9.diff()
    x['ema_distance']=c-x.ema21
    x['hist_slope']=x['hist'].diff()
    x['acceleration']=c.diff().diff()*s
    x['deceleration']=x.acceleration<0
    x['atr_change']=x.atr.diff()
    x['volatility']=c.pct_change().rolling(14).std()
    x['norm_return']=c.pct_change()/x.volatility.replace(0,np.nan)
    x['upper_gap']=x.bollinger_upper-c
    x['lower_gap']=c-x.bollinger_lower
    x['upper_wick']=(h-np.maximum(c,o))/(h-l)
    x['lower_wick']=(np.minimum(c,o)-l)/(h-l)
    x['outside']=(h>h.shift())&(l<l.shift())
    x['inside']=(h<h.shift())&(l>l.shift())
    x['engulf']=((c-o)*(c-o).shift()<0)&(np.maximum(c,o)>=np.maximum(c,o).shift())&(np.minimum(c,o)<=np.minimum(c,o).shift())
    x['double_top']=(h-h.shift().rolling(5).max()).abs()<.15*x.atr
    x['double_bottom']=(l-l.shift().rolling(5).min()).abs()<.15*x.atr
    x['break_high']=h>h.shift()
    x['break_low']=l<l.shift()
    extreme=h if s==1 else -l
    old=extreme.shift().rolling(5).max()
    x['failed_breakout']=(extreme>old)&(s*c<old)
    x['rsi_divergence']=(s*c.diff(5)>0)&(s*x.rsi.diff(5)<0)
    x['relative_volume']=x.volume/x.volume.shift().rolling(20).mean().replace(0,np.nan)
    for key,test in [('spike',x.relative_volume>2),('exhaustion',x.relative_volume<.5),('volume_divergence',(s*c.diff()>0)&(x.volume.diff()<0))]:
        x[key]=test.where(x.relative_volume.notna())
    return x.replace([np.inf,-np.inf],np.nan)

def candidate(a,name,r,delay,buy_override=None):
    z=p.order(a,p.A,r=r,delay=delay)
    buy=buy_override or z['buy']
    loc,_,age=a.bars[5]
    for k,j in enumerate(loc):
        if j>=a.b: break
        if j<=delay: continue
        hi=max(a.high[delay:j])
        if hi<buy*(1.4 if name=='D' else 1.2): continue
        x=a.five.iloc[k]
        if name=='A': ok=x.test_swing
        elif name=='B': ok=x.test_adx and (x.plus-x.minus)*a.sign<0
        elif name=='C': ok=a.close[j-1]<=.9*hi and x.test_ema20
        else: ok=j>5+delay and max(a.high[j-5:j])<hi and a.close[j-1]<a.close[j-6]
        if ok:
            k=min(j+(delay if buy_override is None else 0),len(a.open)-1)
            return p.close(z,k,float(a.open[k]),name)
    return z

def simulate(name,r=.0025,delay=0):
    if name in P: return p.replay(**P[name],cash=CASH,r=r,delay=delay)
    rows=[]
    until={}
    for a in p.pool:
        if a.idx in until and a.t<=until[a.idx]: continue
        z=candidate(a,name,r,delay)
        until[a.idx]=z['exit']
        rows.append(z)
    assert p.metrics(rows)['required']<=CASH
    return rows,[],[]

def setup(data):
    global under,chain,raws
    d,raws,chain=data
    p.setup(d)
    under={(g,i,n,s):x for (g,i),rows in raws.items() for n in [1,3,5,15] for s,x in v.features(rows,n)}
    for a in p.pool:
        a.g=int(a.day>='2026-12-21')
        a.chain=chain[a.idx,str(a.t)]
        a.prevolume={v.stamp(b['timestamp']):float(b['volume'] or 0) for b in a.chain}
        x=under[a.g,a.idx,5,a.sign]
        a.five=x.loc[a.e+M:a.times[-1]]
        assert len(a.five)==len(a.bars[5][0])
    for key,x in under.items(): under[key]=enrich(x,key[-1])

def liquidity(name,rate,carry=True,resting=False):
    """Capacity is known only after a completed minute. Fill whole lots on next open."""
    trades,events=[],[]
    curve=[]
    balance=CASH
    cumulative=0
    unresolved=0
    daily=name in ('P4','P5')
    for day in p.days:
        active={}
        high=realized=0
        halt=False
        for m in range(366):
            now=p.starts[day]+M*m
            prior=realized
            for z in active.values():
                a=z['a']
                if z['q']:
                    prior+=(a.close[m-a.start-1]-z['buy'])*z['q']-z['fee']+z['booked']
            high=max(high,prior)
            if daily and high>=10000 and high-prior>=5000: halt=True
            gone=set()
            def fill(z,buy):
                nonlocal balance
                a=z['a']
                j=m-a.start
                lot=a.q//2
                want=a.q-z['q'] if buy else z['q']
                volume=(a.volume[j] if m<365 else 0) if resting else a.prevolume.get(now-M,0)
                q=min(want,lot*int(rate*volume/lot))
                price=v.p._slippage_price(float(a.close[j] if resting else a.open[j]),.0025,is_buy=buy)
                fee=v.fee(a.idx,price,q,buy) if q else 0
                if buy and price*q+fee>balance: q=0
                events.append(dict(strategy=name,cap=rate,carry=carry,resting=resting,key=a.key,time=now,execution_at=(now+M if resting else now) if q else None,side='buy' if buy else 'sell',
                    requested=want,capacity_volume=volume,observed_volume=a.volume[j],filled=q,remaining=want-q,price=price if q else None,
                    reason=z['reason'],delay=m-z['request']))
                if not q: return
                if buy:
                    balance-=q*price+fee
                    z['buy']=(z['buy']*z['q']+q*price)/(q+z['q'])
                    if not z['q']: z['start']=m+int(resting)
                    z['fee']+=fee
                    z['q']+=q
                    z['size']+=q
                else:
                    balance+=q*price-fee
                    z['booked']+=(price-z['buy'])*q-fee
                    z['q']-=q
            for idx,z in list(active.items()):
                a=z['a']
                j=m-a.start
                if not z['reason']:
                    why='daily' if halt else 'original' if j>=a.b else ''
                    if z['q']:
                        i=z['start']-a.start
                        if name in ('P2','P3','P5'):
                            if j-i>=180 and a.close[j-1]>z['buy']: z['armed']=True
                            if z['armed']: z['stop']=max(z['stop'],.8*max(a.high[i:j]))
                            if name in ('P3','P5'):
                                z['stop']=max(z['stop'],math.ceil((z['buy']-6000/a.q)/a.tick-1e-9)*a.tick)
                            if z['hit'] or a.open[j]<=z['stop']: why='stop'
                        if name in 'ABCD' and z['signal'] is not None and m>=z['signal']: why=name
                    if why: z.update(reason=why,request=m)
                if z['reason']:
                    if z['q']: fill(z,False)
                    if not z['q']:
                        if z['size']:
                            profit=round(z['booked']-z['fee'],2)
                            realized+=profit
                            trades.append(dict(key=a.key,entry=a.times[z['start']-a.start],exit=now+M if resting else now,net=profit,day=day,size=z['size']))
                        gone.add(idx)
                        del active[idx]
            for a in p.signals[day,m]:
                if halt or a.idx in active or a.idx in gone: continue
                active[a.idx]=dict(a=a,q=0,fee=0,buy=0,booked=0,size=0,request=m,reason='',armed=False,stop=0,hit=False,signal=None)
            mtm=realized
            for idx,z in list(active.items()):
                a=z['a']
                j=m-a.start
                if not z['reason'] and z['q']<a.q and j<(5 if carry else 1):
                    fill(z,True)
                if not z['q']:
                    if j>=(4 if carry else 0): del active[idx]
                    continue
                mtm+=z['booked']+((a.close[j] if resting and m<365 else a.open[j])-z['buy'])*z['q']-z['fee']
                if name in ('P3','P5'):
                    z['stop']=max(z['stop'],math.ceil((z['buy']-6000/a.q)/a.tick-1e-9)*a.tick)
                if z['start']<=m and a.low[j]<=z['stop']: z['hit']=True
                if name in 'ABCD' and j<5 and not z['reason'] and z['start']-a.start<a.b:
                    z['signal']=candidate(a,name,.0025,z['start']-a.start,buy_override=z['buy'])['finish']
            curve.append(cumulative+mtm)
        unresolved+=sum(z['q'] for z in active.values())
        cumulative+=mtm
        balance=CASH+cumulative
    metric=v.aggregate(trades) if trades else {}
    return dict(strategy=name,cap=rate,carry=carry,resting=resting,completed=len(trades),unresolved=unresolved,
        supported_net=cumulative if not unresolved else None,marked_change=cumulative,marked_end=curve[-1],mtm_dd=v.dd(np.array(curve)).max(),
        pending_entries=sum(e['side']=='buy' and e['remaining']>0 for e in events),
        max_exit_delay=max((e['delay'] for e in events if e['side']=='sell'),default=0),**metric),events

def daily_audit(runs):
    days=[]
    baseline=runs['P1'][0]
    def dn(n,d): return sum(z['net'] for z in runs[n][0] if z['day']==d)
    for d in p.days:
        rows=[z for z in runs['P4'][0] if z['day']==d]
        if not rows: continue
        first=None
        peak=0
        breach=next((z for z in runs['P4'][2] if z['day']==d),None)
        for m in range(366):
            mark=0
            for z in rows:
                a=p.lookup[z['key']]
                if m>z['finish']: mark+=z['net']
                elif m>z['start']: mark+=(a.close[m-a.start-1]-z['buy'])*a.q-z['entryfee']
            peak=max(peak,mark)
            if mark>=10000 and first is None: first=p.starts[d]+M*m
            if breach and p.starts[d]+M*m==breach['time']: break
        exits=[z for z in rows if z['reason']=='daily_C']
        later=0
        for z in exits:
            a=p.lookup[z['key']]
            later+=max(0,max([net(z,x) for x in a.close[z['j']:a.b]]+[z['net']])-z['net'])
        delta=dn('P4',d)-dn('P1',d)
        days.append(dict(day=d,original=dn('P1',d),v2=dn('P2',d),daily=dn('P4',d),high=peak,activation=first,
            trigger=breach['time'] if breach else None,fills=' | '.join(f"{z['symbol']} {z['exit']} @ {z['sell']}" for z in exits),
            protected=max(0,delta),upside_missed=later,prevented=sum(e['decision']=='daily' and e['day']==d for e in runs['P4'][1]),
            missed_original=sum(z['day']==d and z['key'] not in {x['key'] for x in rows} for z in baseline),delta=delta))
    frame=pd.DataFrame(days)
    save('daily_profit_protection_audit',frame)
    diff=frame.delta
    con=dict(total=diff.sum(),without_dec8=diff[frame.day!='2026-12-08'].sum(),without_best=diff.sum()-diff.max(),
        without_two=diff.sum()-diff.nlargest(2).sum(),best_date=frame.loc[diff.idxmax(),'day'],best_pct=100*diff.max()/diff.sum(),
        improved=sum(diff>.005),worse=sum(diff<-.005))
    save('improvement_concentration',[con])
    violations=[]
    for z in runs['P4'][0]:
        if not z['volume_flag']: continue
        a=p.lookup[z['key']]
        for i,price in [(0,z['buy']),(z['j'],z['sell'])]:
            if a.volume[i]>=a.q: continue
            violations.append(dict(**z,time=a.times[i],minute_volume=a.volume[i],prior_volume=a.volume[i-1],
                ratio=a.q/a.volume[i] if a.volume[i] else 'undefined zero volume',price=price,
                volume_decreases=sum(np.diff(a.volume)<0),lot_multiple_pct=100*np.mean(a.volume%(a.q//2)==0),
                units='underlying units inferred from lot multiples',net_share_pct=100*z['net']/frame.daily.sum()))
    save('liquidity_violation_audit',violations)
    return con

def diagnostics(rows):
    peaks,points,pulls,miles,decay,details=[],[],[],[],defaultdict(list),{}
    for z in rows:
        a=p.lookup[z['key']]
        b=a.b
        h,c=a.high[:b],a.close[:b]
        i=int(h.argmax())
        j=int(c.argmax())
        k=int(a.open[1:b+1].argmax())+1
        highnet=net(z,h[i])
        cn=np.array([net(z,x) for x in c])
        key=a.key
        base=dict(key=key,day=a.day,index=a.idx,side=a.side,expiry_day=z['dte']==0,month=a.e.month)
        labels={}
        for n in (1,3,5,15):
            ux=under[a.g,a.idx,n,a.sign]
            ox=enrich(next(v.features(a.chain,n))[1],1)
            joint=ux.add_prefix('spot_').join(ox.add_prefix('option_'),how='left')
            joint=joint.loc[a.e.replace(hour=9,minute=15):a.times[b]]
            joint['premium_return']=joint.option_close/z['buy']-1
            joint['favorable_spot_return']=a.sign*(joint.spot_close/a.initial.close-1)
            joint['weak_option']=(joint.option_close<joint.option_open)&((joint.spot_close-joint.spot_open)*a.sign>0)
            joint['slowdown']=joint.option_close.diff().diff()<0
            labels[n]=joint
            for offset in [-60,-45,-30,-20,-15,-10,-5,-3,-2,-1,0,1,2,3,5,10,15,20,30]:
                q=i+offset
                if not 0<=q<b: continue
                stamp=a.times[q+1]
                available=joint.loc[:stamp]
                if available.empty: continue
                last=available.iloc[-1]
                points.append(dict(**base,offset=offset,frame=n,asof=stamp,completed=last.name,
                    rejection=1-c[q]/max(h[:q+1]),**last.to_dict()))
        one=labels[1].loc[a.e+M:a.times[b]]
        details[key]=one
        assert len(one)==b
        peak=z['buy']
        counting=False
        count=corrections=0
        for q,x in enumerate(c):
            if x>peak:
                peak=x
                counting=False
                if q<i: count+=1
            elif peak>z['buy'] and not counting and (peak-x)>=.2*(peak-z['buy']):
                counting=True
                if q<i: corrections+=1
                snapshot=one.iloc[q]
                for horizon in [5,10,15,30,60,999]:
                    future=c[q+1:q+1+horizon]
                    recovered=bool(len(future) and max(future)>peak)
                    if recovered: label='A'
                    elif len(future)<horizon and horizon!=999: label='E'
                    elif len(future)==0: label='E'
                    elif max(future)-min(future)<.01*x: label='D'
                    elif future[-1]<x and np.mean(future<x)>=.6: label='C'
                    else: label='B'
                    protected=net(z,a.open[q+1])-z['net']
                    pulls.append(dict(**base,time=a.times[q+1],horizon='exit' if horizon==999 else str(horizon),
                        first=not any(y['key']==key for y in pulls) if horizon==5 else False,
                        prior_high=peak,close=x,outcome=label,recovered=recovered,winner=z['net']>0,
                        delta=protected,missed=max(0,max(future,default=x)-a.open[q+1])*a.q,
                        adx=snapshot.spot_adx,adx_down=snapshot.spot_adx_slope<0,
                        adverse_di=(snapshot.spot_plus-snapshot.spot_minus)*a.sign<0,
                        rsi=snapshot.option_rsi,rsi_down=snapshot.option_rsi_slope<0,
                        structure=snapshot.spot_test_swing,weak_option=snapshot.weak_option,
                        macd_down=snapshot.option_hist_slope<0))
        peaks.append(dict(**z,high=h[i],peak=a.times[i],peak_minute=i,peak_net=highnet,peak_pct=100*highnet/z['cost'],
            best_close=c[j],close_stamp=a.times[j+1],close_net=cn[j],best_next_open=a.open[k],open_stamp=a.times[k],
            next_net=net(z,a.open[k]),giveback=highnet-z['net'],capture=100*z['net']/highnet if highnet>0 else None,
            surrendered_pct=100*(1-z['net']/highnet) if highnet>0 else None,after_peak=b-i,
            intermediate_highs=count,corrections=corrections,max_pre_peak_drop=v.dd(c[:i+1]).max()*a.q))
        for lag in [1,2,3,5,7,10,15,20,30,45,60]:
            decay[lag].append((i+lag<=b,net(z,a.open[min(i+lag,b)])))
        for kind,thresholds,values in [('INR',[2500,5000,7500,10000,12500,15000,20000,25000,30000],cn),
            ('pct',[10,20,30,40,50,75,100],100*(c/z['buy']-1))]:
            for num,target in enumerate(thresholds):
                q=v.first(values>=target,None)
                if q is None: continue
                nxt=v.first(values>=thresholds[num+1],None) if num+1<len(thresholds) else None
                later=np.r_[cn[q:],z['net']]
                miles.append(dict(**base,kind=kind,target=target,time=a.times[q+1],period='morning' if a.times[q+1].hour<12 else 'afternoon',
                    trend='strong' if one.iloc[q].spot_regime=='sustained' else 'other',profit=cn[q],
                    extra=max(later)-cn[q],maximum=max(later),dd=v.dd(later).max(),
                    next_hit=100*int(nxt is not None) if num+1<len(thresholds) else None,
                    next_minutes=nxt-q if nxt is not None else None,
                    below=100*int((z['net'] if kind=='INR' else 100*(z['sell']/z['buy']-1))<target),
                    loss=100*int(z['net']<0),remaining=len(a.open)-q-2))
    peaks=pd.DataFrame(peaks).sort_values('giveback',ascending=False)
    save('trade_peak_reconstruction',peaks)
    save('top_10_profit_giveback',peaks.head(10))
    points=pd.DataFrame(points)
    save('peak_indicator_analysis',points)
    pull=pd.DataFrame(pulls)
    save('temporary_pullback_vs_reversal',pull)
    stats=[]
    for h,g in pull.groupby('horizon'):
        g=g[g.outcome!='E']
        for field in ['adx_down','adverse_di','rsi_down','structure','weak_option','macd_down']:
            hit=g[g[field]]
            first=hit.drop_duplicates('key')
            rev=g[g.outcome=='C']
            stats.append(dict(horizon=h,feature=field,triggers=len(hit),trades=len(first),days=first.day.nunique(),
                detection=hit[hit.outcome=='C'].key.nunique()/max(1,rev.key.nunique()),
                false_exit=first.recovered.mean(),recovered_winners=sum(first.winner&first.recovered),
                protected=first.delta.clip(lower=0).mean(),upside_missed=first.missed.mean(),net_effect=first.delta.mean()))
    save('reversal_feature_comparison',stats)
    decay=pd.DataFrame([dict(lag=l,available=sum(a for a,b in items),trades=len(items),net=sum(vals),capture=100*sum(vals)/390638.8,
        surrendered=390638.8-sum(vals),average=np.mean(vals),median=np.median(vals),delta=sum(vals)-135973.15)
        for l,items in decay.items() for vals in [[b for a,b in items]]])
    save('post_peak_profit_decay',decay)
    mf=pd.DataFrame(miles)
    save('milestone_crossings',mf)
    agg=[]
    for field in ['all','index','side','expiry_day','month','period','trend']:
        for (kind,target,group),g in mf.assign(segment='all' if field=='all' else mf[field]).groupby(['kind','target','segment']):
            agg.append(dict(kind=kind,target=target,field=field,group=group,trades=len(g),days=g.day.nunique(),
                extra=g.extra.mean(),median_extra=g.extra.median(),maximum=g.maximum.max(),drawdown=g.dd.mean(),
                next_pct=g.next_hit.mean(),below_pct=g.below.mean(),loss_pct=g.loss.mean(),next_minutes=g.next_minutes.mean(),
                remaining=g.remaining.mean()))
    for kind,level in [('INR',30000),('pct',100)]:
        if not any(x['kind']==kind and x['target']==level for x in agg):
            agg.append(dict(kind=kind,target=level,field='all',group='all',trades=0,days=0))
    save('profit_milestone_analysis',agg)
    return peaks,points,pull,decay,pd.DataFrame(agg),details

def tests(runs,peaks):
    slips,delays,comparison,allfills,liq,logs=[],[],[],[],[],[]
    common=peaks.set_index('key')
    top=set(peaks.nlargest(3,'net').key)
    base=v.daily(runs['P1'][0],p.days)
    for name in NAMES:
        rows=runs[name][0]
        logs.extend(dict(strategy=name,**z) for z in rows)
        for r in [.001,.0025,.005,.0075,.01,.015]:
            slips.append(dict(strategy=name,rate=r,**p.metrics(simulate(name,r)[0])))
        for delay in [0,1,2]:
            delays.append(dict(strategy=name,delay=delay,**p.metrics(simulate(name,delay=delay)[0])))
        for cap in [.05,.1,.2]:
            for carry in [True,False]:
                m,fills=liquidity(name,cap,carry)
                liq.append(m)
                allfills.extend(fills)
        match=[z for z in rows if z['key'] in common.index]
        denom=sum(common.loc[z['key'],'peak_net'] for z in match)
        diff=v.daily(rows,p.days)-base
        retained=sum(z['net'] for z in match)
        extras=[z for z in rows if z not in match]
        comparison.append(dict(strategy=name,**p.metrics(rows),matched=len(match),matched_net=retained,
            capture=100*retained/denom,giveback=denom-retained,additional=len(extras),extra_net=sum(z['net'] for z in extras),
            extra_peak=sum(net(z,max(p.lookup[z['key']].high[:z['j']],default=z['raw'])) for z in extras),
            retention=100*sum(z['net'] for z in match if z['key'] in top)/common.loc[list(top),'net'].sum(),
            mean_minutes=np.mean([z['minutes'] for z in rows]),
            mean_after_high=np.mean([z['minutes']-p.lookup[z['key']].high[:z['j']].argmax() for z in rows if z['j']>0]),
            mean_after_original_peak=np.mean([max(0,z['minutes']-common.loc[z['key'],'peak_minute']) for z in match]),
            without_best=diff.sum()-diff.max(),slip1=slips[-2]['net'],delay1=delays[-2]['net'],delay2=delays[-1]['net'],
            liquidity10=liq[-4]['supported_net'],marked10=liq[-4]['marked_change'],unfilled10=liq[-4]['unresolved']))
    strict=[]
    for name in NAMES:
        for rate in [.05,.10,.20]:
            metric,events=liquidity(name,rate,True,True)
            assert all(e['filled']<=e['observed_volume']*rate+.0001 for e in events)
            strict.append(metric)
            allfills.extend(events)
    save('completed_volume_limits',strict)
    f=pd.DataFrame(comparison)
    save('chronological_portfolio_comparison',f)
    save('five_portfolio_leaderboard',f.iloc[:5].sort_values('net',ascending=False))
    save('causal_peak_exit_experiments',f.iloc[[5,6,7,8,4]].assign(rule=list('ABCDE')))
    save('portfolio_trades',logs)
    save('realistic_execution_results',liq)
    save('partial_fill_results',allfills)
    save('slippage_sensitivity',slips)
    save('execution_delay_sensitivity',delays)
    return f,pd.DataFrame(slips),pd.DataFrame(liq)

def individual(rank,row,x,runs):
    a=p.lookup[row.key]
    b=a.b
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1480" height="1160" font-family="Segoe UI" fill="#23394d"><rect width="100%" height="100%" fill="#fbfcfe"/>',
         f'<text x="42" y="36" font-size="22">{rank}. {a.sym}  /  {a.day}  /  {a.e:%H:%M} to {row.exit:%H:%M} IST  /  giveback INR {row.giveback:,.2f}</text>']
    px=lambda i:110+i*1300/b
    palette=['#046585','#da7735','#8046aa','#42794b','#b54355']
    exits={name:next((z['j'] for z in runs[name][0] if z['key']==a.key),None) for name in P}
    for j,(label,q) in enumerate([('Entry',0),('Peak',row.peak_minute),('Original',b),('V2',exits['P2']),('Stop',exits['P3']),('Daily',exits['P4'])]):
        if q is not None:
            col=palette[j%5]
            svg.append(f'<text x="{50+j*230}" y="73" fill="{col}">{label} {a.times[q]:%H:%M}</text><path d="M{px(q)} 88V1100" stroke="{col}" stroke-dasharray="5 5" opacity=".7"/>')
    pnl=(a.close[:b]-row.buy)*a.q-row.entryfee
    running=np.maximum.accumulate(pnl)
    for panel,(title,series,prefix) in enumerate([
        ('Spot: SuperTrend / EMA9 / EMA21',[x.spot_supertrend,x.spot_ema9,x.spot_ema21],'spot_'),
        ('Option: SuperTrend / EMA9 / EMA21 / high',[x.option_supertrend,x.option_ema9,x.option_ema21,np.maximum.accumulate(a.high[:b])],'option_'),
        ('Open INR / maximum / giveback',[pnl,running,running-pnl],''),
        ('RSI14 / ADX14 option / RSI14 / ADX14 spot',[x.option_rsi,x.option_adx,x.spot_rsi,x.spot_adx],''),
        ('Option volume',[a.volume[:b]],'')]):
        y=106+panel*203
        data=np.hstack(series+([x[prefix+'high'],x[prefix+'low']] if prefix else []))
        lo,hi=np.nanmin(data),np.nanmax(data)
        if panel==4: lo=0
        py=lambda value:y+172-146*(value-lo)/max(.001,hi-lo)
        svg.append(f'<text x="110" y="{y}">{title}</text><path d="M110 {y+172}h1300" stroke="#b9c6d2"/><text x="8" y="{y+34}">{hi:,.1f}</text><text x="8" y="{y+172}">{lo:,.1f}</text>')
        if prefix:
            for i,(o,h,l,c) in enumerate(zip(*(x[prefix+field] for field in ['open','high','low','close']))):
                color='#23806b' if c>=o else '#ce5542'
                svg.append(f'<path d="M{px(i)} {py(h)}V{py(l)}" stroke="{color}"/><path d="M{px(i)} {py(o)}V{py(c)}" stroke="{color}" stroke-width="{min(8,860/b)}"/>')
        for j,arr in enumerate(series):
            pts=' '.join(f'{px(i):.1f},{py(value):.1f}' for i,value in enumerate(arr) if np.isfinite(value))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{palette[j]}" stroke-width="1.55"/>')
    for i in range(0,b,max(5,b//10)):
        svg.append(f'<text x="{px(i)}" y="1130">{a.times[i]:%H:%M}</text>')
    (OUT/'charts'/f'trade_{rank:02}.svg').write_text(''.join(svg)+'</svg>')
    def first(mask):
        hit=x.index[mask]
        return str(hit[0].time()) if len(hit) else 'none'
    result=dict(symbol=a.sym,day=a.day,exit=row.reason,weak=first(x.option_rsi_slope<0),structure=first(x.spot_test_swing),
        corrections=row.corrections)
    for n in 'ABCD':
        z=candidate(a,n,.0025,0)
        result[n]=round(z['net']-row.net,2)
        result[n+'_time']=z['exit'] if z['j']<b else None
    return result

def visuals(runs,diags,results):
    peaks,points,pulls,decay,miles,details=diags
    f,slips,liq=results
    p.OUT=OUT
    (OUT/'charts').mkdir()
    notes=[individual(i,row,details[row.key],runs) for i,row in enumerate(peaks.head(10).itertuples(),1)]
    save('ten_trade_diagnostics',notes)
    def plot(name,title,x,series):
        chart(name,title,{key:(np.array(x),np.asarray(vals,dtype=float)) for key,vals in series.items()})
    plot('peaks','INR by giveback rank | hindsight',range(1,35),dict(actual=peaks.net,high=peaks.peak_net,close=peaks.close_net))
    plot('giveback','Ten largest givebacks in INR',range(1,11),dict(surrendered=peaks.head(10).giveback))
    plot('decay','Hindsight capture % by lag in minutes',decay.lag,dict(capture=decay.capture))
    pt=points[points.frame==1].groupby('offset')[['option_rsi','spot_adx']].mean()
    plot('indicators','Completed indicators relative to peak minute',pt.index,pt.to_dict('list'))
    g=pulls[pulls.horizon!='exit'].copy()
    g['horizon']=g.horizon.astype(int)
    counts=pd.crosstab(g.horizon,g.outcome)
    plot('pullbacks','Outcomes by horizon in minutes',counts.index,dict(recovered=counts.A,reversed=counts.C,censored=counts.E))
    m=miles[(miles.field=='all')&(miles.kind=='INR')].dropna(subset=['next_pct'])
    plot('milestones','Next milestone reached (%) vs INR',m.target,dict(continuation=m.next_pct))
    paths={n:p.path(runs[n][0]) for n in P}
    day=pd.DataFrame({'IST':p.clock})
    for n,x in paths.items():
        for field in ['realized','unrealized','equity','drawdown','capital']:
            day[n+'_'+field]=x[field]
        day[n+'_daily']=x['equity']-np.repeat(np.r_[0,v.daily(runs[n][0],p.days).cumsum()[:-1]],375)
    save('paper_comparison_timeline',day)
    one=day[day.IST.dt.strftime('%Y-%m-%d')=='2026-12-08'].copy()
    for z in runs['P1'][0]:
        if z['day']=='2026-12-08':
            a=p.lookup[z['key']]
            for field in ['open','high','low','close','volume']:
                one[a.idx+'_'+field]=one.IST.map(dict(zip(a.times[:a.b],getattr(a,field)[:a.b])))
            one[a.idx+'_pnl']=p.path([z])['equity'][one.index]
    save('december_8_forensic_analysis',one)
    plot('dec8','Dec 8 running INR from 09:15 IST',range(375),{n:one[n+'_daily'] for n in ['P1','P4','P5']})
    for field in ['equity','drawdown']:
        plot(field,field+' INR by session minute',range(len(day)),{n:x[field] for n,x in paths.items()})
    plot('execution','Slippage % vs net INR',slips[slips.strategy=='P1'].rate*100,{n:slips[slips.strategy==n].net for n in P})
    plot('liquidity','Prior volume cap % vs marked INR | unresolved exits included',[5,10,20],
         {n:liq[(liq.strategy==n)&liq.carry].marked_change for n in P})
    return pd.DataFrame(notes)
def chart(name,title,series):
    from html import escape
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="540" font-family="Segoe UI, sans-serif" fill="#18314b"><rect width="100%" height="100%" fill="#fafbfc"/>',
         f'<text x="32" y="40" font-size="22" font-weight="bold">{escape(title)}</text>']
    X,Y=np.hstack(list(series.values()))
    lo,hi=min(0,min(Y)),max(1,max(Y))
    left,right=min(X),max(X)
    px=lambda x:112+950*(x-left)/max(1,right-left)
    py=lambda y:470-360*(y-lo)/(hi-lo)
    for val in np.linspace(lo,hi,6):
        svg.append(f'<path d="M112 {py(val)}h950" stroke="#ccd7df"/><text x="104" y="{py(val)+5}" text-anchor="end">{val:,.0f}</text>')
    for val in np.linspace(left,right,6):
        svg.append(f'<text x="{px(val)}" y="506" text-anchor="middle">{val:,.1f}</text>')
    for j,(label,(xs,ys)) in enumerate(series.items()):
        color=['#176f86','#d35526','#6255ab','#956e1a','#22855b'][j]
        svg.append(f'<text x="{112+190*j}" y="78" fill="{color}">{escape(label)}</text>')
        pts=[(px(x),py(y)) for x,y in zip(xs,ys)]
        path=' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{path}"/>')
        if len(pts)<100: svg.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>' for x,y in pts)
    (OUT/'charts'/(name+'.svg')).write_text(''.join(svg)+'</svg>',encoding='utf8')



# The live path only consumes market data. One SQLite transaction commits each
# state transition with its events. Market endpoints never receive an order.
def depth_fill(book,quantity,lot,buy):
    levels=book['sell' if buy else 'buy']
    available=sum(int(x['quantity']) for x in levels if x['price']>0)
    left=min(quantity,available//lot*lot)
    size=left
    value=0
    for x in levels:
        if x['price']<=0: continue
        used=min(left,int(x['quantity']))
        value+=used*x['price']
        left-=used
    return size,value/size if size else None

def localnow(): return datetime.now(IST).replace(tzinfo=None)
def live(folder):
    import sqlite3,queue
    from kite_client import api_key,create_kite_client
    from kiteconnect import KiteTicker
    from instrument_universe import select_instruments
    from backtest_kingmaker import traditional_pivots
    frozen=json.loads((folder/'validation_manifest.json').read_text())
    today=localnow().date()
    if localnow().time()>=datetime.strptime('15:30','%H:%M').time(): raise ValueError('After session close')
    if today.isoformat()<=frozen['cutoff']: raise ValueError('Forward dates only')
    if frozen['source']!=p.digest(Path(__file__)) or frozen['parameters']!=P: raise ValueError('Version mismatch')
    for f,h in frozen['dependencies'].items():
        if not f.endswith('.csv') and p.digest(p.ROOT/f)!=h: raise ValueError('Dependency changed')
    db=sqlite3.connect(folder/'forward.sqlite')
    db.execute('PRAGMA locking_mode=EXCLUSIVE')
    db.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,stamp TEXT,kind TEXT,payload TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS snapshot(id INTEGER PRIMARY KEY,state TEXT)')
    def event(kind,**payload):
        db.execute('INSERT INTO events(stamp,kind,payload) VALUES(?,?,?)',(str(localnow()),kind,json.dumps(payload,default=str)))
    def commit():
        db.execute('INSERT OR REPLACE INTO snapshot VALUES(1,?)',(json.dumps(state,default=str),))
        db.commit()
    previous=db.execute('SELECT state FROM snapshot WHERE id=1').fetchone()
    state=json.loads(previous[0]) if previous else {}
    if state.get('day')!=str(today):
        if any(x['positions'] for x in state.get('accounts',{}).values()): raise RuntimeError('Unreconciled prior positions')
        old=state.get('accounts',{})
        accounts={}
        for name in P:
            last=old.get(name,{})
            accounts[name]=dict(cash=last.get('cash',CASH),start=last.get('cash',CASH),positions={},peak=0,
                high=last.get('high',CASH),dd=last.get('dd',0),count=last.get('count',0),halt=False,realized=0,blocked={})
        state=dict(day=str(today),accounts=accounts,bars={'NIFTY':[],'SENSEX':[]},invalid=False,done=False)
    if state['done']: raise ValueError('Session already closed')
    data=v.load_replay_data(D/'candles',v.p.DEFAULT_INSTRUMENT_MASTER,date(2026,12,21),today-timedelta(days=1))
    history={}
    pivots={}
    for idx in state['bars']:
        previous_days=[d for d,_,ok in data.sessions if ok and (idx,d) in data.index_bars]
        if not previous_days: raise ValueError('Prior day unavailable')
        pivots[idx]=traditional_pivots(data.index_bars[idx,previous_days[-1]])[1:]
        history[idx]=v.p.build_market_data(data,idx).ordered_bars
    kite=create_kite_client()
    uni=select_instruments(kite,today)
    meta=uni.metadata
    tokens={x['symbol']:t for t,x in meta.items()}
    ticker=KiteTicker(api_key(),kite.access_token)
    feed=queue.Queue()
    def connected(ws,response):
        ws.subscribe(list(meta))
        ws.set_mode(ws.MODE_FULL,list(meta))
        feed.put(('connected',localnow(),None))
    ticker.on_connect=connected
    ticker.on_ticks=lambda ws,ticks:feed.put(('ticks',localnow(),ticks))
    ticker.on_close=lambda ws,code,msg:feed.put(('disconnected',localnow(),code))
    ticker.on_error=lambda ws,code,msg:feed.put(('error',localnow(),code))
    ticker.on_reconnect=lambda ws,count:feed.put(('reconnecting',localnow(),count))
    current={}
    seen={}
    last=localnow()
    boundary=last.replace(second=0,microsecond=0)
    start=datetime.combine(today,v.k.SESSION_OPEN)
    cutoff=datetime.combine(today,v.k.FORCE_EXIT_TIME)
    if last>start: state['invalid']=True
    if any(z['symbol'] not in tokens for acc in state['accounts'].values() for z in acc['positions'].values()):
        raise RuntimeError('Held contract outside current subscription')
    def request(name,z,reason,at):
        if z.get('action')=='sell': return
        z.update(action='sell',reason=reason,signal=str(at),submitted=str(localnow()))
        event('intent',strategy=name,position=z)
    def force(at):
        for name,acc in state['accounts'].items():
            acc['halt']=True
            for idx,z in list(acc['positions'].items()):
                if z['qty']: request(name,z,'squareoff',at)
                else:
                    event('cancel_entry',strategy=name,position=z)
                    del acc['positions'][idx]
    def completed(at):
        if at<=start or at>cutoff: return
        indicators={}
        choices=defaultdict(list)
        for tok,bar in current.items():
            item=meta[tok]
            if item['option_type']=='INDEX':
                state['bars'][item['index']].append(dict(bar,timestamp=str(at-M),partial=0,volume=0))
            else:
                choices[item['index'],item['option_type'],str(at-M)].append(dict(item,close=bar['close']))
        if any(tokens[i] not in current for i in state['bars']):
            state['invalid']=True
            event('missing_index',time=at)
        if at.minute%5==0:
            for idx,bars in state['bars'].items():
                complete=v.k.aggregate_bars(bars,5)
                if complete and v.stamp(complete[-1]['timestamp'])==at:
                    indicators[idx]=v.k.calculate_indicators(list(history[idx])+complete)[-1]
        for name,acc in state['accounts'].items():
            positions=acc['positions']
            mark=acc['realized']
            valid=True
            for idx,z in list(positions.items()):
                if z['action']=='buy' and (at-v.stamp(z['signal']))>=M:
                    event('entry_timeout',strategy=name,position=z)
                    if not z['qty']:
                        del positions[idx]
                        continue
                    z['action']='hold'
                if not z['qty']: continue
                bar=current.get(tokens[z['symbol']])
                if not bar:
                    valid=False
                    event('missing_option',strategy=name,symbol=z['symbol'])
                    continue
                mark+=z['booked']+(bar['close']-z['buy'])*z['qty']-z['fees']
                if name in ['P2','P3','P5']:
                    z['max']=max(z['max'],bar['high'] if at-M>=v.stamp(z['entered']) else bar['close'])
                    if at-v.stamp(z['entered'])>=180*M and bar['close']>z['buy']: z['armed']=True
                    if z['armed']: z['stop']=max(z['stop'],.8*z['max'])
                if idx in indicators and v.k.exit_reason(z['side'],indicators[idx]): request(name,z,'SuperTrend',at)
            if valid:
                acc['peak']=max(acc['peak'],mark)
                eq=acc['start']+mark
                acc['high']=max(acc['high'],eq)
                acc['dd']=max(acc['dd'],acc['high']-eq)
                event('minute',strategy=name,time=at,equity=eq,daily=mark,peak=acc['peak'],realized=acc['realized'],unrealized=mark-acc['realized'],drawdown=acc['high']-eq)
                if name in ['P4','P5'] and acc['peak']>=10000 and acc['peak']-mark>=5000:
                    acc['halt']=True
                    for idx,z in list(positions.items()):
                        if z['qty']: request(name,z,'giveback',at)
                        else: del positions[idx]
            if not v.k.ENTRY_START<=at.time()<v.k.ENTRY_CUTOFF: continue
            for idx,ind in indicators.items():
                side=v.p.kingmaker_entry_side(ind,resistance_1=pivots[idx][0],support_1=pivots[idx][1],config=v.parent)
                if not side: continue
                pick=v.p.select_option_contract(index=idx,side=side,signal_time=at,spot_close=ind.close,options_by_time=choices,selection_mode='kingmaker')
                if not pick or state['invalid'] or not valid or acc['halt'] or idx in positions or acc['blocked'].get(idx)==str(at):
                    event('rejected',time=at,strategy=name,index=idx,occupied=idx in positions,halt=acc['halt'],invalid=state['invalid'],missing=not pick)
                    continue
                opt=pick[0]
                z=positions[idx]=dict(symbol=opt['symbol'],lot=opt['lot_size'],qty=0,fees=0,buy=0,booked=0,side=side,
                    action='buy',signal=str(at),submitted=str(localnow()),stop=0,armed=False,max=0)
                event('intent',strategy=name,position=z)
    def process(tick,received):
        token=tick.get('instrument_token')
        exchange=tick.get('exchange_timestamp')
        if token not in meta or not isinstance(exchange,datetime): return
        if exchange.tzinfo: exchange=exchange.astimezone(IST).replace(tzinfo=None)
        if not 0<=(localnow()-exchange).total_seconds()<=2 or exchange<boundary: return
        price=float(tick.get('last_price') or 0)
        if price<=0: return
        book=tick.get('depth') or {}
        signature=(exchange,price,str(book))
        if token in seen and (signature==seen[token] or exchange<seen[token][0]): return
        seen[token]=signature
        bar=current.setdefault(token,dict(open=price,low=price,high=price,close=price))
        bar.update(low=min(price,bar['low']),high=max(price,bar['high']),close=price)
        item=meta[token]
        idx=item['index']
        if not book.get('buy') or not book.get('sell'): return
        bid,ask=book['buy'][0],book['sell'][0]
        if not 0<bid['price']<=ask['price']: return
        for name,acc in state['accounts'].items():
            z=acc['positions'].get(idx)
            if not z or z['symbol']!=item['symbol']: continue
            if z['qty']: z['max']=max(z['max'],price)
            if z['qty'] and bid['price']<=z['stop']: request(name,z,'stop',received)
            if z['action']=='hold': continue
            if exchange<v.stamp(z['submitted']): continue
            fingerprint=hashlib.sha256(str(book).encode()).hexdigest()
            if z.get('used')==fingerprint: continue
            buy=z['action']=='buy'
            want=2*z['lot']-z['qty'] if buy else z['qty']
            size,px=depth_fill(book,want,z['lot'],buy)
            now=localnow()
            quote=dict(strategy=name,symbol=z['symbol'],exchange=exchange,receipt=received,signal=z['signal'],
                submitted=z['submitted'],bid=bid,ask=ask,spread=ask['price']-bid['price'],depth=book,action=z['action'])
            if not size:
                event('insufficient_depth',**quote,remaining=want)
                continue
            fee=v.p._order_fee(index=idx,price=px,quantity=size,is_buy=buy)
            amount=fee['total_charges_inr']
            if buy and acc['cash']<px*size+amount:
                event('cash_reject',**quote,remaining=want)
                if not z['qty']: del acc['positions'][idx]
                else: z['action']='hold'
                continue
            z['used']=fingerprint
            if buy:
                acc['cash']-=px*size+amount
                z['buy']=(z['buy']*z['qty']+px*size)/(z['qty']+size)
                z['fees']+=amount
                z['qty']+=size
                z.setdefault('entered',str(now))
                z['max']=max(z['max'],px)
                if size==want: z['action']='hold'
                if name in ('P3','P5'): z['stop']=max(z['stop'],math.ceil((z['buy']-6000/(2*z['lot']))*20-1e-9)/20)
            else:
                z['booked']+=(px-z['buy'])*size-amount
                z['qty']-=size
                acc['cash']+=px*size-amount
            event('fill',**quote,filled=size,remaining=want-size,price=px,fill=now,charges=fee,
                slippage=(px-ask['price'] if buy else bid['price']-px),latency_ms=(now-v.stamp(z['submitted'])).total_seconds()*1000)
            if not z['qty']:
                netp=z['booked']-z['fees']
                acc['realized']+=netp
                acc['count']+=1
                event('trade',strategy=name,net=netp,position=z,checkpoint=acc['count'] if acc['count'] in frozen['checkpoints'] else None)
                acc['blocked'][idx]=str(now.replace(second=0,microsecond=0))
                del acc['positions'][idx]
    event('startup',day=today,late=state['invalid'])
    commit()
    ticker.connect(threaded=True)
    connected_now=False
    try:
        while localnow()<cutoff+10*M:
            try: kind,received,batch=feed.get(timeout=.5)
            except queue.Empty: kind,received,batch='timer',localnow(),None
            now=localnow()
            if now>=cutoff: force(now)
            if kind=='ticks':
                last=received
                if not connected_now: connected_now=True
            elif kind!='timer':
                event(kind,code=batch)
                connected_now=kind=='connected'
                if now>=start and kind!='connected': state['invalid']=True
            if connected_now and now-last>timedelta(seconds=8) and now>=start:
                event('feed_timeout')
                connected_now=False
                state['invalid']=True
            while now>=boundary+M:
                boundary+=M
                completed(boundary)
                current.clear()
            if kind=='ticks' and now>=start:
                for tick in batch: process(tick,received)
            if now>=cutoff and not any(a['positions'] for a in state['accounts'].values()): break
            if db.in_transaction: commit()
        for name,a in state['accounts'].items():
            event('reconciliation',strategy=name,day=today,cash=a['cash'],net=a['realized'],open=a['positions'],
                  balanced=not a['positions'] and abs(a['cash']-a['start']-a['realized'])<.01,invalid=state['invalid'])
        state['done']=True
        commit()
    finally:
        ticker.close()
        db.close()

def violation_stress(runs):
    """Isolate the flagged daily exit. A halted portfolio cannot re-enter."""
    result=[]
    for n in ['P4','P5']:
        for cap in [.05,.1,.2]:
            rows=[dict(z) for z in runs[n][0]]
            flagged=next(z for z in rows if z['volume_flag'])
            a=p.lookup[flagged['key']]
            i=flagged['j']
            j=next(j for j in range(i,len(a.open)) if a.volume[j-1]*cap>=a.q)
            before=flagged['net']
            p.close(flagged,j,float(a.open[j]),'delayed_daily')
            result.append(dict(strategy=n,participation=cap,delay=j-i,execution=flagged['exit'],
                prior_volume=a.volume[j-1],actual_volume=a.volume[j],net_change=flagged['net']-before,**p.metrics(rows)))
    save('isolated_liquidity_sensitivity',result)
    return pd.DataFrame(result)

def research_report(diags,results,runs,notes,con,isolated):
    peaks,points,pulls,decay,miles,details=diags
    f,slip,liq=results
    table=lambda frame,cols:v.table(frame,cols.split())
    first=pulls[pulls.horizon=='exit'].drop_duplicates('key')
    assert len(first)==33 and first.recovered.sum()==31
    checks=[]
    for n in 'ABCD':
        for z in runs['P1'][0]:
            a=p.lookup[z['key']]
            w=candidate(a,n,.0025,0)
            if w['j']>=a.b: continue
            j=w['j']
            checks.append(dict(rule=n,key=a.key,day=a.day,exit=w['exit'],original=z['net'],alternative=w['net'],
                recovered=max(a.close[j:a.b])>max(a.close[:j]),delta=w['net']-z['net'],
                hurt_winner=z['net']>0 and w['net']<z['net'],upside=max(0,max(a.close[j:a.b])-w['raw'])*a.q))
    checks=pd.DataFrame(checks)
    save('candidate_matched_signals',checks)
    damage=checks.groupby('rule').agg(changes=('key','size'),dates=('day','nunique'),hurt_winners=('hurt_winner','sum'),
        recovered=('recovered','sum'),average_delta=('delta','mean'),average_upside=('upside','mean')).reset_index()
    save('candidate_signal_summary',damage)
    strict=pd.read_csv(OUT/'completed_volume_limits.csv')
    ref=peaks.head(10).giveback.sum()
    attached=pd.read_csv(OUT/'reversal_feature_comparison.csv')
    rate30=attached[attached.horizon=='30']
    page=f"""# Kingmaker Phase 4 | Peak detection and profit retention

**Independent validation pending.** All performance here is retrospective. Rule D had the highest modeled net, but its drawdown was close to the original. P4 gave the strongest historical combination of net and drawdown among the five paper accounts. Its lead depends heavily on December 17 and cannot be established with executable historical quotes. Keep P1 as control and P2 as a comparison with no flagged volume. Continue P3–P5 separately. No live recommendation.

## Executable research | chronological results

{table(f,'strategy trades net nov dec win_rate pf closed_dd mtm_dd largest_loss expectancy')}

{table(f,'strategy matched matched_net additional extra_net capture giveback retention mean_minutes mean_after_high without_best')}

Capture and giveback use only matching original entries and their original high references. Retention is the percentage of the top three original winners retained. Mean after-high duration uses each actual holding window. Without-best is the paired improvement versus P1 excluding its best improvement day. P1 is original, P2 is V2, P3 adds a ₹6,000 gross stop to V2, P4 adds daily giveback to original, P5 combines V2, ₹6,000 and giveback. A–D supplement original. E is P5. All use two lots and ₹{CASH:,.0f} from the previous paper manifest. No leverage. Same-index eligibility resumes only after the exit timestamp. Slippage is 0.25% on each side plus the Phase 2 fee helper.

## Hindsight only | questions 1–4

1. Momentum usually strengthened into the high. Mean one-minute option RSI rose from 60.31 ten minutes before to 70.66 one minute before. Spot ADX rose from 29.68 to 36.58. Five minutes after the high mean option RSI was 56.06. These are selected windows with varying coverage. They give little advance warning.
2. At the first 20% running-profit retracement, 31 of 33 trades later exceeded the preceding closing high. A confirmed spot swing break was more selective than falling RSI at 30 minutes, but many reversals had no break. By original exit eight of 15 trades with that feature had recovered on the first such signal. No reliable separator emerged.
3. The three hindsight benchmarks were ₹{peaks.peak_net.sum():,.2f} intrabar, ₹{peaks.close_net.sum():,.2f} completed close and ₹{peaks.next_net.sum():,.2f} best subsequent open. At one minute after the high candle started, aggregate net had fallen to ₹{decay.iloc[0].net:,.2f}. By ten minutes it was ₹{decay.iloc[5].net:,.2f}. Earlier original exits carry forward. No assumption that the high was tradable.
4. The top ten gave back ₹{ref:,.2f}, or {100*ref/254665.65:.2f}% of total theoretical giveback. Five positions reached ₹20,000 at a completed close and all five finished below it. Of 13 reaching 40% premium appreciation, eight reached 50%. High expansion can still precede continuation.

{table(decay,'lag available net capture surrendered delta')}

### Recovery comparison at 30 minutes

{table(rate30,'feature triggers trades days detection false_exit recovered_winners protected upside_missed net_effect')}

A pullback starts once per new profitable closing record when the drop reaches 20% of that record's gain over slipped entry. A = strictly higher later close, E = insufficient follow-up without observed recovery, D = range under 1% of signal close, C = lower ending close with at least 60% of future closes below signal, B = remaining incomplete rebounds. Recovery takes priority. The exit horizon stops at the last pre-exit close. Detection is distinct trades with at least one flagged C divided by trades containing C. False exit is the fraction of first eligible signals per trade that recovered. Positive protection is clipped at zero, net effect includes losses, upside is gross. Repeated pullbacks share trade and date exposure. Censored outcomes are excluded from these descriptive comparisons. Financial effects use next open versus actual exit. Do not treat these labels as signals.

## Questions 5–12 | execution and concentration

5. Rule D armed after 40% appreciation and exited at a completed 5m boundary when the last five minutes failed to match the prior high and premium fell versus five minutes earlier. Its matched capture reached 42.83% with three extra entries losing ₹2,770.79. P4 also exceeded 40%. No rule reached 45%, 50%, 55% or 60%. A, B and C underperformed. Early weakness also occurred in continuing trends.

{table(damage,'rule changes dates hurt_winners recovered average_delta average_upside')}

6. D gained ₹28,572.37 after modeled fees and slippage versus original. The one-minute delayed net was ₹142,788.35. Achievable live profit is unknown. One and two minute delays shift both sides and respect 15:20. Slippage tests rerun entry-dependent thresholds.
7. P4's SENSEX 82100 CE expiring Nov 26 requested 40 units at 10:03 on Nov 16 against zero volume. The ratio is undefined. The ₹911.2661 slipped exit generated ₹2,636.76 net for the trade. The 10:04 bar was also zero. Volume decreases 136 times and is always a multiple of 20 in the window. The local collector differences cumulative volume. The archive is consistent with incremental units, but independent exchange verification and historical depth are unavailable. A targeted delay using prior completed volume preserves the historical lead in this isolated test. Portfolio-wide caps leave unresolved positions, so superiority on actual fills remains unproven.
8. P4 beat original by ₹{con['without_dec8']:,.2f} excluding Dec 8. Best date {con['best_date']} contributed {con['best_pct']:.2f}% of the total ₹{con['total']:,.2f} improvement. Removing it leaves ₹{con['without_best']:,.2f}, and removing the best two leaves ₹{con['without_two']:,.2f}. Eight dates improved and six deteriorated. Dec 8 armed at 09:52 and triggered at 10:34, earning ₹36,096.54 versus ₹24,688.87. It exited before the later 11:32 equity peak, preserving ₹11,407.67 of the ₹23,821.46 later surrendered.
9. P3 reduced base single-loss risk but lost much of the net advantage with delay. A two-minute delay increased its MTM drawdown to ₹49,788.39 versus ₹39,041.14 for P2. Stops do not guarantee execution prices.
10. P5 earned ₹150,550.57, above P2 and P3 but below P4, with ₹22,444.98 MTM drawdown. Its advantage versus original disappeared excluding the best date.
11. P4 leads on base net/MTM drawdown among the five accounts. P2 is the simpler unflagged benchmark. P5 is more defensive in the base case but sensitive to slippage. No clear execution-resilient winner.
12. Monitor exactly P1–P5 in parallel. Rule D stays exploratory. No additional search or substitution into the frozen validation accounts.

{table(f,'strategy volume_flags slip1 delay1 delay2 liquidity10 marked10 unfilled10')}

### Only the flagged daily exit delayed to first eligible whole fill

{table(isolated,'strategy participation delay execution prior_volume actual_volume net mtm_dd')}

### Strict participation after resting through a complete candle

Only orders submitted before the end of the minute can use that completed minute's volume, priced at its close with slippage. No execution is assigned beyond 15:20. This leaves mandatory liquidation requests at 15:20 unresolved. Marked results are diagnostics. Each filled slice was checked against observed participation. In contrast, the isolated timing test above can still encounter zero actual volume, including the 20% case.

{table(strict[strict.strategy.isin(['P1','P4','P5','D'])],'strategy cap completed unresolved supported_net marked_change mtm_dd')}

### Prior-minute capacity proxy with carried entries

{table(liq[liq.carry],'strategy cap completed unresolved supported_net marked_change mtm_dd')}

Previous complete minute volume times participation, rounded down to whole lots, budgets the next open. It is a capacity proxy, never known current-minute liquidity. Partial entries remain eligible for up to five minutes, or only one in the no-carry comparison. Incomplete exits continue through 15:20 and block re-entry. Each partial execution is charged independently. Stop touches execute on the following open or at a gap open. Unresolved amounts are summed units across days. When open quantities remain, supported net is blank. Marked changes sum isolated session marks at cutoff, resetting exposure for the next day without claiming a sale. Drawdowns use this marked series. Closed-trade statistics in those rows cover completed trades only. No unfilled order is assigned a fictitious price.

## Individual trade review

Original held each position until the first completed 5m adverse SuperTrend direction or mandatory square-off. Weak is the first falling one-minute option RSI, structure the first confirmed one-minute adverse swing break. Corrections count threshold pullbacks before the final high. A–D are matched net differences in INR, zero if unchanged. See ten_trade_diagnostics.csv for exact exit times and candidate_signal_summary.csv for damage to other winners. Charts use blue, orange, violet and green in label order. Different lines may coincide.

{table(notes,'day symbol exit weak structure corrections A B C D')}

## Audit and limitations | question 13

Phase 3 used C on both original and V2, yielding identical totals. C recomputes realized net plus prior completed close marks less buy costs each minute. The session maximum starts at zero. At a peak of at least ₹10,000 and a subsequent drop of at least ₹5,000, it sells at the next open and blocks new signals until next day. Exit fees and adverse slippage enter on fills. Existing combined tests used model B, a ₹10,000 loss limit, with ₹5,000 or ₹7,500 stops. P5 is distinct.

Feature timestamps are completed bars aligned at 09:15. Offset zero includes the peak candle only after completion. Indicators use V2 source-block history for spot and same-day pre-entry history for options. Missing warm-up values stay unavailable. RSI divergence compares five-bar price and RSI changes. Double extremes use 0.15 ATR tolerance against the preceding five bars. Relative volume uses 20 previous bars. Milestones use net close liquidation marks or premium change. Remaining minutes run to square-off. Morning is before noon. Trend is measured on completed spot bars. Historical depth, spreads, OI, Greeks and IV are unavailable. Dec 9 is incomplete. All original dates are development data.

Need fresh quote history, consistent contract coverage, measured latency, depth replenishment, disconnections, settlement and independent dates before any deployment assessment. The paper runner consumes Kite market data only. It has not been exercised on a fresh authenticated session. Checkpoints are monitoring events, never approval for real money.
"""
    (OUT/'KINGMAKER_PHASE4_RESEARCH_REPORT.md').write_text(page,encoding='utf8')

def export(folder):
    import sqlite3
    db=sqlite3.connect((folder/'forward.sqlite').as_uri()+'?mode=ro',uri=True)
    logs=[dict(id=i,logged=stamp,kind=kind,**json.loads(payload)) for i,stamp,kind,payload in db.execute('SELECT * FROM events ORDER BY id')]
    out=folder/datetime.now().strftime('snapshot_%Y%m%d_%H%M%S')
    out.mkdir()
    for kind in ['minute','intent','fill','trade','reconciliation','rejected']:
        pd.DataFrame([z for z in logs if z['kind']==kind]).to_csv(out/(kind+'.csv'),index=False)
    rec=pd.DataFrame([z for z in logs if z['kind']=='reconciliation' and z['balanced'] and not z['invalid']])
    if len(rec): rec.pivot(index='day',columns='strategy',values='net').dropna().to_csv(out/'paired_daily.csv')
    print(out)

def run(data=None):
    global OUT
    OUT=D/datetime.now().strftime('kingmaker_phase4_peak_%Y%m%d_%H%M%S')
    OUT.mkdir()
    print(OUT,flush=True)
    (OUT/'validation_manifest.json').write_text(json.dumps(manifest(),indent=2))
    setup(prepare() if data is None else data)
    runs={n:simulate(n) for n in NAMES}
    reference=pd.read_csv(P3/'replay_trades.csv')
    audit=[]
    for name,prior in zip(P,['original',p.B,'V2_stop_6000','P2_C_5000']):
        source=reference[reference.strategy==prior].set_index('key')
        assert len(source)==len(runs[name][0])
        for z in runs[name][0]:
            old=source.loc[z['key']]
            assert abs(z['net']-old.net)<.005 and str(z['exit'])==old.exit and z['symbol']==old.symbol
            audit.append(dict(strategy=name,**z,recorded=old.net,difference=z['net']-old.net))
    save('baseline_reconciliation',audit[:34])
    save('prior_portfolio_reconciliation',audit)
    con=daily_audit(runs)
    isolated=violation_stress(runs)
    diags=diagnostics(runs['P1'][0])
    results=tests(runs,diags[0])
    notes=visuals(runs,diags,results)
    research_report(diags,results,runs,notes,con,isolated)
    sources=[dict(file=str(f.relative_to(p.ROOT)),sha256=p.digest(f)) for folder in [v.prev,p.V2,P3] for f in folder.iterdir() if f.suffix in ['.md','.json','.csv']]
    save('prior_source_inventory',sources)
    unseen=[str(f) for f in D.rglob('*minute_????????.csv') if f.stem[-8:].isdigit() and f.stem[-8:]>'20261226']
    save('forward_validation_status',[dict(strategy=n,status='pending',fresh=0,checkpoints='25 50 75 100',later_files=json.dumps(unseen)) for n in P])
    (OUT/'PAPER_FORWARD.md').write_text(f"""# Quote-only paper monitoring

In PowerShell from the project folder, use the existing Kite market-data login and prior archived candles. Start before 09:15 IST on a fresh session. Keep the host on IST and its clock synchronized.

    Set-Location C:\scalping-assistant
    .\.venv\Scripts\python.exe -B kingmaker_phase4_peak_research.py --live data\{OUT.name}

After shutdown, export a new timestamped read-only snapshot of the ledger.

    .\.venv\Scripts\python.exe -B kingmaker_phase4_peak_research.py --export data\{OUT.name}

Kite full-mode subscription uses the existing nearest-expiry instrument universe. No order API is used. Each account starts at ₹{CASH:,}. Depth fills use whole lots and the observed bid or ask levels. Slippage is measured versus top of book. Each partial fill incurs its own fees. Stale, crossed, duplicate and pre-submission quotes are ignored. Residual entries expire after one minute. Exits wait for usable quotes. At 15:20 liquidation begins even without a new signal. Unfilled positions at shutdown remain flagged and prevent a fresh session.

One process per folder. The SQLite event journal and transactional state snapshot preserve open positions and counters. Restart with the same command. A late start or index gap disables new entries for the day. Reconnection resubscribes and existing risk exits remain monitored. Missing price information can delay exits. Use complete archived prior sessions in data/candles for pivots and history. Do not treat missed sessions as trading observations.

The first 25, 50, 75 and 100 closed trades per portfolio are flagged in trade.csv. Paired results include only shared, reconciled sessions without invalid data. Deployment and credentials are external to this research.
""",encoding='utf8')
    print('Research completed',OUT)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    actions=cli.add_mutually_exclusive_group()
    actions.add_argument('--live',type=Path)
    actions.add_argument('--export',type=Path)
    args=cli.parse_args()
    if args.live: live(args.live.resolve())
    elif args.export: export(args.export.resolve())
    else: run()
