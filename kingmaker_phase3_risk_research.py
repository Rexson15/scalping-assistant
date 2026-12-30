"""Kingmaker Phase 3. Local, read-only archive inputs and isolated paper outputs."""
import argparse, hashlib, json, math, itertools, csv
from pathlib import Path
from datetime import datetime, timedelta, date
from collections import defaultdict
import numpy as np
import pandas as pd
import kingmaker_phase2_exit_research_v2 as v

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
V2 = DATA/'kingmaker_phase2_exit_research_v2_20261225_194923'
A,B,S = 'original','trail_180_20_A_1',v.old[0]
CASH = [20000,30000,50000,75000,100000,150000,200000,300000]
MONEY = [2000,3000,4000,5000,6000,7500,10000,12500]
DAILY = [5000,7500,10000,12500,15000,20000]
MIN = timedelta(minutes=1)
SEED = 2631
def configs():
    rules={A:dict(model=A),B:dict(model=B),S:dict(model=S)}
    for tag,model in [('P2',A),('V2',B)]:
        for m in MONEY: rules[f'{tag}_stop_{m}']=dict(model=model,money=m)
        for mode in 'ABC':
            for m in (DAILY if mode!='C' else [5000,10000]):
                rules[f'{tag}_{mode}_{m}']=dict(model=model,mode=mode,limit=m)
        for m in [5000,7500]:
            rules[f'{tag}_combined_{m}']=dict(model=model,money=m,mode='B',limit=10000)
    return rules
RULES=configs()
STRESS=[A,B,'P2_stop_7500','V2_stop_7500','V2_B_10000','V2_combined_7500']
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    files=[Path(__file__),Path(v.__file__),Path(v.v.__file__),Path(v.p.__file__),Path(v.k.__file__),
           v.p.DEFAULT_INSTRUMENT_MASTER]+[ROOT/'adaptive_paper_v2'/f for f in
           ['strategy_variant_common.py','stratergy1kingmaker.py','backtest_kingmaker.py','backtest_rexjesusstratergy.py']]
    return dict(sources={str(f.relative_to(ROOT)):digest(f) for f in files},rules=RULES,
        forward=[A,B,'V2_stop_6000'],parent=v.parent,supertrend=[v.k.SUPERTREND_LENGTH,v.k.SUPERTREND_MULTIPLIER],
        trail=v.spec[B],activation='First completed close above slipped buy at age >=180, 80% of running high since entry, latched',
        lots=2,slippage=.0025,capital=300000,stress=STRESS,seed=SEED,
        selection='Among changed portfolios prioritize >=90% V2 net and lower MTM DD, then net/MTM DD',
        giveback_arm=10000,validation='Only complete newly collected dates after 2026-12-26, frozen parallel accounts, no tuning',
        checkpoints=[25,50,75,100])
def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.6f')
def prepare():
    d=v.audit()
    pool,gaps=v.inputs(d)
    return pool,d[0],d[3],gaps,{i+' '+str(t):o['strike'] for _,i,t,_,o,_,_ in d[1]}
def setup(data):
    global pool,lookup,days,starts,clock,signals,refs
    pool,refs,cov,gaps,strikes=data
    days=sorted(set(str(z['session_date']) for z in cov))
    starts={d:datetime.fromisoformat(d+' 09:15') for d in days}
    clock=[starts[d]+i*MIN for d in days for i in range(375)]
    signals=defaultdict(list)
    lookup={a.key:a for a in pool}
    master=pd.read_csv(v.p.DEFAULT_INSTRUMENT_MASTER,low_memory=False)
    master=master[master.name.isin(['NIFTY','SENSEX'])&master.instrument_type.isin(['CE','PE'])]
    exact=dict(zip(master.tradingsymbol,master.tick_size))
    for a in pool:
        assert np.array_equal(a.elapsed,np.arange(len(a.times))) and a.t==a.e
        ticks=master[(master.name==a.idx)&(master.instrument_type==a.side)].tick_size.unique()
        assert len(ticks)==1
        a.tick=float(exact.get(a.sym,ticks[0]))
        a.tick_source='symbol' if a.sym in exact else 'family'
        a.strike=strikes[a.idx+' '+str(a.t)]
        a.start=int((a.e-starts[a.day])/MIN)
        signals[a.day,a.start].append(a)

def order(a,model,lots=2,r=.0025,money=0,pct=0,delay=0,cost=1,missing=False,gap=False):
    q=a.q//2*lots
    i=delay
    buy=v.p._slippage_price(float(a.open[i]),r,is_buy=True)
    entryfee=v.fee(a.idx,buy,q,True)*cost
    end=len(a.open)-1
    j=a.b
    reason='squareoff' if j==end else 'SuperTrend'
    activation=None
    level=None
    raw=float(a.open[j])
    if model==S:
        j,raw,_,_=v.exit_rule(a,v.spec[S],buy)
        if j<a.b: reason='stagnation'
    if model==B:
        arm=v.first((a.elapsed[:a.b]>=180+i)&(np.r_[False,a.close[:a.b-1]]>buy),a.b)
        if arm<a.b:
            activation=a.times[arm]
            levels=np.maximum.accumulate(a.high[i:a.b])*.8
            hit=v.first(a.low[arm:a.b]<=levels[arm-i-1:-1],a.b-arm)+arm
            if hit<a.b:
                j=hit
                level=float(levels[j-i-1])
                raw=min(float(a.open[j]),level)
                reason='trail'
    protective=None
    if money or pct:
        target=buy-money/q if money else buy*(1-pct/100)
        protective=math.ceil(target/a.tick-1e-9)*a.tick
        hit=i+v.first(a.low[i:a.b]<=protective,a.b-i)
        if hit<j or (hit==j and level is not None and protective>level):
            j=hit
            level=protective
            raw=min(float(a.open[j]),level)
            reason='protect'
    if delay or missing:
        # Suppress the intended execution print in the missing-fill stress.
        j=min(end,j+(1 if missing else delay))
        raw=float(a.open[j])
    if gap and level is not None:
        raw=min(raw,.95*level)
    z=dict(key=a.key,day=a.day,index=a.idx,side=a.side,symbol=a.sym,strike=a.strike,expiry=a.expiry,
        dte=(date.fromisoformat(a.expiry[:10])-a.e.date()).days,entry=a.times[i],buy=buy,quantity=q,
        start=a.start+i,cost=buy*q,entryfee=entryfee,i=i,activation=activation,stop=level,planned=money,
        tick=a.tick,tick_source=a.tick_source,protective=protective,rate=r,mult=cost)
    return close(z,j,raw,reason)

def close(z,j,raw,reason):
    a=lookup[z['key']]
    sell=v.sell(raw,z['rate'])
    q=z['quantity']
    fee=v.fee(a.idx,sell,q,False)*z['mult']
    net=round((sell-z['buy'])*q-z['entryfee']-fee,2)
    z.update(exit=a.times[j],finish=a.start+j,j=j,sell=sell,raw=raw,exitfee=fee,net=net,reason=reason,
        minutes=j-z['i'],volume_flag=min(a.volume[z['i']],a.volume[j])<q,
        overshoot=max(0,-net-z['planned']) if reason=='protect' and z['planned'] else 0)
    return z

def replay(model,mode='',limit=0,cash=300000,subset=None,**kw):
    trades,events,breaches=[],[],[]
    balance=cash
    for d in days:
        active={}
        realized=high=0
        halted=False
        for m in range(366):
            gone=set()
            prior=realized
            for z in active.values():
                a=lookup[z['key']]
                if m>z['start']:
                    prior+=(a.close[m-a.start-1]-z['buy'])*z['quantity']-z['entryfee']
            for idx,z in list(active.items()):
                if z['finish']<=m and (z['finish']<m or z['raw']>=lookup[z['key']].open[z['j']] or z['reason'] not in ('trail','protect')):
                    balance+=z['cost']+z['entryfee']+z['net']
                    realized+=z['net']
                    if z['finish']==m: gone.add(idx)
                    del active[idx]
            if mode and not halted:
                mark=prior if mode!='A' else realized
                high=max(high,mark)
                if (mode=='A' and realized<=-limit) or (mode=='B' and mark<=-limit) or (mode=='C' and high>=10000 and high-mark>=limit):
                    halted=True
                    if mode!='A':
                        for z in active.values():
                            a=lookup[z['key']]
                            j=m-a.start
                            j=min(len(a.times)-1,j+kw.get('delay',0)+int(kw.get('missing',False)))
                            if j>z['j'] or (j==z['j'] and z['raw']>=a.open[j]):
                                realized+=z['net']
                                balance+=z['cost']+z['entryfee']+z['net']
                                continue
                            close(z,j,float(a.open[j]),'daily_'+mode)
                            z.update(stop=None,activation=z['activation'] if z['activation'] and z['activation']<=z['exit'] else None)
                            balance+=z['cost']+z['entryfee']+z['net']
                            realized+=z['net']
                        active.clear()
                    breaches.append(dict(day=d,time=starts[d]+MIN*m,mark=mark,realized=realized,high=high,
                        overshoot=max(0,(high if mode=='C' else 0)-limit-realized)))
            for a in signals[d,m]:
                if subset is not None and a.key not in subset: continue
                why='daily' if halted else 'occupied' if a.idx in active or a.idx in gone else ''
                if not why:
                    z=order(a,model,**kw)
                    debit=z['cost']+z['entryfee']
                    if debit>balance: why='cash'
                    else:
                        balance-=debit
                        assert balance>=0
                        active[a.idx]=z
                        trades.append(z)
                events.append(dict(day=d,key=a.key,symbol=a.sym,decision=why or 'filled'))
        assert not active
    return trades,events,breaches

def path(rows,detail=False):
    n=len(clock)
    realized,op,cl,low,capital,charges,liquidation=np.zeros((7,n))
    positions=defaultdict(list)
    for z in rows:
        a=lookup[z['key']]
        i,j=z['i'],z['j']
        start=days.index(a.day)*375+z['start']
        end=start+j-i
        q=z['quantity']
        for arr,prices in [(op,a.open),(cl,a.close),(low,a.low)]:
            arr[start:end]+=(prices[i:j]-z['buy'])*q-z['entryfee']
        capital[start:end]+=z['cost']+z['entryfee']
        realized[end]+=z['net']
        charges[start]+=z['entryfee']
        charges[end]+=z['exitfee']
        if detail:
            for m in range(i,j):
                price=float(a.open[m])
                px=v.sell(price,z['rate'])
                liquidation[start+m-i]+=(price-px)*q+v.fee(a.idx,px,q,False)
                positions[start+m-i].append(dict(index=a.idx,side=a.side,strike=a.strike,expiry=a.expiry,
                    entry=z['buy'],premium=price,quantity=q,value=price*q,key=a.key))
    realized=realized.cumsum()
    equity=realized+op
    return dict(realized=realized,unrealized=op,equity=equity,minute_close=realized+cl,adverse=realized+low,
        high=np.maximum.accumulate(equity),drawdown=v.dd(equity),capital=capital,cash_used=capital-realized,
        paid_fees=charges.cumsum(),liquidation=liquidation,positions=positions)

def streakloss(values):
    return max([0]+[-sum(g) for bad,g in itertools.groupby(values,lambda x:x<0) if bad])

def metrics(rows,capital=300000):
    x=path(rows)
    nets=np.array([z['net'] for z in sorted(rows,key=lambda z:z['exit'])])
    m=v.aggregate(rows) if rows else dict(trades=0,net=0,nov=0,dec=0,closed_dd=0,largest_loss=0,pf=None,loss_streak=0)
    series=v.daily(rows,days)
    dd=x['drawdown'].max()
    m.update(mtm_dd=dd,ratio=m['net']/dd if dd else 0,close_mtm_dd=v.dd(x['minute_close']).max(),
        adverse_dd=(x['high']-x['adverse']).max(),required=math.ceil(x['cash_used'].max()*100)/100,
        capital_peak=x['capital'].max(),fees=x['paid_fees'][-1],worst_day=series.min(),
        lowest_equity=capital+x['equity'].min(),dd_pct_start=100*dd/capital,
        dd_pct_peak=max(100*x['drawdown']/(capital+x['high'])),return_pct=100*m['net']/capital,
        loss_pct=100*max(0,-m['largest_loss'])/capital,consecutive_loss=streakloss(nets),
        volume_flags=sum(z['volume_flag'] for z in rows))
    return m

def episodes(rows,x,capital):
    result=[]
    mask=x['drawdown']>.00001
    for first,last in np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2):
        p=first-1
        t=first+int(np.argmax(x['drawdown'][first:last]))
        affected=[z for z in rows if z['entry']<=clock[t] and z['exit']>clock[p]]
        recovered=last<len(clock)
        finish=min(last,len(clock)-1)
        result.append(dict(peak=clock[p],trough=clock[t],recovery=clock[last] if recovered else None,
            peak_equity=x['equity'][p],trough_equity=x['equity'][t],drawdown=x['drawdown'][t],
            dd_pct=100*x['drawdown'][t]/(capital+x['high'][t]),trades=len(affected),
            days=t//375-p//375+1,underwater=finish-p,recovery_minutes=finish-t if recovered else None,
            sessions_underwater=finish//375-p//375+1,recovery_sessions=finish//375-t//375+1 if recovered else None,
            realized_loss=x['realized'][p]-x['realized'][t],unrealized_drop=x['unrealized'][p]-x['unrealized'][t],
            fees=x['paid_fees'][t]-x['paid_fees'][p],instruments=','.join(z['symbol'] for z in affected),
            reasons=','.join(z['reason'] for z in affected),recovered=recovered,p=p,t=t,end=finish))
    return sorted(result,key=lambda z:-z['drawdown'])

def forensic(name,rows):
    x=path(rows,True)
    capital=metrics(rows)['required']
    ep=episodes(rows,x,capital)
    worst=ep[0]
    p,t,end=[worst[i] for i in ['p','t','end']]
    assert abs(worst['drawdown']-42071.77)<.005
    parts=[]
    for z in rows:
        if z['exit']<=clock[p] or z['entry']>clock[t]: continue
        y=path([z])
        parts.append(dict(strategy=name,**z,peak_open=y['unrealized'][p],trough_open=y['unrealized'][t],
            contribution=y['equity'][p]-y['equity'][t],realized_loss=y['realized'][p]-y['realized'][t],
            fee_change=y['paid_fees'][t]-y['paid_fees'][p],surrendered=max(0,y['unrealized'][p])-max(0,y['unrealized'][t]),
            open_loss_change=min(0,y['unrealized'][p])-min(0,y['unrealized'][t])))
    assert abs(sum(z['contribution'] for z in parts)-worst['drawdown'])<.001
    frame=pd.DataFrame({k:w for k,w in x.items() if k!='positions'})
    frame['timestamp_IST']=clock
    frame['day']=[str(t.date()) for t in clock]
    frame['strategy']=name
    frame['positions']=[json.dumps(x['positions'][i]) for i in range(len(clock))]
    frame['dd_pct_min_cash']=100*frame.drawdown/(capital+frame.high)
    frame['liquidatable']=frame.equity-frame.liquidation
    stats=pd.DataFrame(ep)
    daily=v.daily(rows,days)
    summary=dict(strategy=name,**metrics(rows),episodes=len(ep),avg_dd=stats.drawdown.mean(),median_dd=stats.drawdown.median(),
        p90_dd=stats.drawdown.quantile(.9),max_underwater=stats.underwater.max(),mean_recovery=stats.recovery_minutes.mean(),
        worst_two=np.convolve(daily,np.ones(2),'valid').min(),worst_five=np.convolve(daily,np.ones(5),'valid').min(),
        intraday=max(v.dd(day).max() for day in x['equity'].reshape(-1,375)),overnight=0,
        min_pnl=x['equity'].min(),below_start=x['equity'].min()<0)
    return frame,frame.iloc[p:end+1],stats.head(10).assign(strategy=name),parts,summary

def analyze(rows,vrows):
    analysis=[]
    for z in rows:
        a=lookup[z['key']]
        n=z['j']
        low,high=a.low[:n],a.high[:n]
        net=lambda price:(price-z['buy'])*a.q-z['entryfee']
        values=net(a.open[:n])
        first=v.first(values>0,n)
        sustained=next((i for i in range(n) if np.all(values[i:]>0) and z['net']>0),None)
        peak=int(high.argmax())
        early=values[1:min(16,n)]
        tags=[]
        if len(early) and early[0]<0: tags.append('A')
        if max(values)>0 and z['net']<0: tags.append('B')
        if len(early) and np.max(abs(early))<.03*z['cost']: tags.append('C')
        if a.sign*(a.spot[min(14,n-1)]-a.initial.close)<0: tags.append('D')
        if np.min(np.diff(values))<-.05*z['cost']: tags.append('E')
        if n>=30 and np.mean(np.diff(values)<0)>.55: tags.append('F')
        rev=np.maximum.accumulate(values[::-1])[::-1]
        running=np.maximum.accumulate(values)
        rec=(rev>=running)&(running>0)
        analysis.append(dict(**z,mae=max(0,-net(low.min())),mfe=max(0,net(high.max())),
            low_minute=int(low.argmin()),high_minute=peak,max_loss_pct=max(0,100*(1-low.min()/z['buy'])),
            profitable_minutes=sum(values>0),negative_minutes=sum(values<0),crossings=sum(np.diff(np.sign(values))!=0),
            underlying_move=a.spot[n-1]-a.initial.close,option_move=z['sell']-z['buy'],
            first_profit=first if first<n or z['net']>0 else None,sustained=sustained,
            before_profit=max(0,-net(min(low[:first],default=z['buy']))),
            before_peak=max(0,-net(min(low[:peak],default=z['buy']))),
            reversals=sum((values[:-1]>=0)&(values[1:]<0)),surrender_before_recovery=max((running-values)[rec],default=0),
            longest_below=v.streak(a.open[:n]-z['buy']),evidence=','.join(tags),
            **{f'minute_{i}':values[i] for i in [1,3,5,10,15,20,30,45,60,90,120,150,180] if i<n}))
    frame=pd.DataFrame(analysis)
    save('winning_trade_mae_analysis',frame[frame.net>0])
    save('losing_trade_analysis',frame[frame.net<0])
    thresholds=[]
    for kind,levels in [('money',[1000,2000,3000,4000,5000,6000,7500,10000,12000]),('pct',[5,10,15,20,25,30,35,40,50])]:
        for level in levels:
            delta=[]
            for z in rows:
                w=order(lookup[z['key']],A,**{kind:level})
                if w['reason']=='protect': delta.append((z['net'],w['net']-z['net']))
            thresholds.append(dict(kind=kind,level=level,winners=sum(n>0 for n,d in delta),losers=sum(n<0 for n,d in delta),
                winners_exceeding=sum((frame.net>0)&(frame['mae' if kind=='money' else 'max_loss_pct']>level)),
                sacrificed=-sum(d for n,d in delta if n>0),avoided=sum(d for n,d in delta if n<0),effect=sum(d for n,d in delta)))
    save('temporary_loss_recovery',thresholds)
    seven=[]
    for z,w in zip(rows,vrows):
        assert z['key']==w['key']
        if z['net']==w['net']: continue
        a=lookup[z['key']]
        seven.append(dict(**w,original_exit=z['exit'],original_net=z['net'],delta=w['net']-z['net'],
            max_premium=max(a.high[:w['j']]),later_close_high=max(a.close[w['j']:a.b])>max(a.close[:w['j']]),
            expiry_day=w['dte']==0))
    save('v2_seven_trade_analysis',seven)
    paired=pd.DataFrame(dict(day=days,original=v.daily(rows,days),v2=v.daily(vrows,days)))
    paired['delta']=paired.v2-paired.original
    paired['share_pct']=100*paired.delta/paired.delta.sum()
    paired['without_day']=paired.delta.sum()-paired.delta
    save('v2_improvement_concentration',paired)
    prior=pd.read_csv(V2/'trade_by_trade_comparison.csv')
    prior=prior[(prior.scope=='frozen')&prior.strategy.isin([B,'trail_150_20_A_1','trail_180_15_A_1','trail_180_20_A_0','trail_180_20_B_1'])]
    save('v2_neighbors',prior.groupby('strategy').agg(net=('net','sum'),worsened=('delta',lambda x:sum(x<0)),lost=('delta',lambda x:x[x<0].sum()),gained=('delta',lambda x:x[x>0].sum())).reset_index())
    return frame,pd.DataFrame(seven),paired

def compare(rows,reference):
    orig={z['key']:z['net'] for z in reference}
    new={z['key']:z['net'] for z in rows}
    extra=new.keys()-orig.keys()
    gone=orig.keys()-new.keys()
    base=v.daily(reference,days)
    actual=v.daily(rows,days)
    return dict(additional=len(extra),missed=len(gone),added_net=sum(new[k] for k in extra),
        missed_net=sum(orig[k] for k in gone),missed_wins=sum(orig[k]>0 for k in gone),
        losses_reduced=sum(orig[k]<0 and new[k]>orig[k] for k in new.keys()&orig.keys()),
        losses_increased=sum(orig[k]<0 and new[k]<orig[k] for k in new.keys()&orig.keys()),
        affected_days=sum(abs(actual-base)>.005),losses_avoided=sum(np.minimum(0,actual)-np.minimum(0,base)),
        net_change=sum(actual-base),worst_day_change=min(actual)-min(base))

def risk(reference):
    board,logs,events,limits=[],[],[],[]
    for name,kw in RULES.items():
        rows,e,b=replay(**kw)
        ref=reference.get(kw['model'],reference[A])
        m=metrics(rows)
        baseline=metrics(ref)
        wins={z['key'] for z in ref if z['net']>0}
        group=next((s for s in ['combined','stop'] if '_'+s+'_' in name),'daily' if 'mode' in kw else 'control')
        m.update(strategy=name,family=group,**kw,**compare(rows,ref),v2_retained=100*m['net']/147782.68,
            retained=100*m['net']/baseline['net'],mtm_reduction=100*(1-m['mtm_dd']/42071.769),
            closed_change=m['closed_dd']-baseline['closed_dd'],breach_days=len(b),
            daily_overshoot=max((z['overshoot'] for z in b),default=0),stop_overshoot=max(z['overshoot'] for z in rows),
            stopped_winners=sum(z['reason']=='protect' and z['key'] in wins for z in rows))
        board.append(m)
        logs.extend(dict(strategy=name,**z) for z in rows)
        events.extend(dict(strategy=name,**z) for z in e)
        limits.extend(dict(strategy=name,**z) for z in b)
    f=pd.DataFrame(board)
    f['priority']=(f.v2_retained>=90)&(f.mtm_reduction>0)
    f['all_primary']=f.priority&(f.mtm_dd<25000)&(f.closed_dd<15000)&(f.pf>3)&(f.nov>0)&(f.dec>0)&(f.largest_loss>-12617.75)
    f=f.sort_values(['priority','ratio'],ascending=False).set_index('strategy',drop=False)
    save('chronological_replay_results',f)
    save('risk_management_leaderboard',f)
    save('monetary_stop_results',f[f.family=='stop'])
    save('daily_loss_limit_results',f[f.family=='daily'])
    save('replay_trades',logs)
    save('replay_decisions',events)
    save('daily_breaches',limits)
    return f

def capital_tests():
    requirements,scenarios=[],[]
    for model,lots in itertools.product([A,B],[1,2]):
        full=replay(model,lots=lots)[0]
        amounts=[z['cost'] for z in full]
        m=metrics(full)
        assert len(replay(model,lots=lots,cash=m['required'])[0])==len(full)
        requirements.append(dict(strategy=model,lots=lots,**m,min_purchase=min(amounts),mean_purchase=np.mean(amounts),
            median_purchase=np.median(amounts),max_purchase=max(amounts),realized_deficit=-path(full)['realized'].min()))
        for cash in CASH:
            rows,e,_=replay(model,lots=lots,cash=cash)
            scenarios.append(dict(strategy=model,lots=lots,cash=cash,**metrics(rows,cash),
                rejected=sum(z['decision']=='cash' for z in e),all_entries=[z['key'] for z in rows]==[z['key'] for z in full]))
    save('capital_requirement_analysis',requirements)
    save('one_lot_vs_two_lots',scenarios)
    return pd.DataFrame(requirements),pd.DataFrame(scenarios)

def stress(names):
    tests=[]
    for name in names:
        kw=RULES[name]
        full=replay(**kw)[0]
        for rate in [.001,.0025,.005,.0075,.01,.015]:
            tests.append(dict(strategy=name,test='slip',pct=100*rate,**metrics(replay(**kw,r=rate)[0])))
        for tag,option in [('delay1',dict(delay=1)),('delay2',dict(delay=2)),('fees150',dict(cost=1.5)),
                            ('missing_exit',dict(missing=True)),('gap5',dict(gap=True))]:
            tests.append(dict(strategy=name,test=tag,**metrics(replay(**kw,**option)[0])))
        for k in (1,3):
            tests.append(dict(strategy=name,test=f'remove_{k}_winners',**metrics(sorted(full,key=lambda z:-z['net'])[k:])))
        for k in (1,2):
            omit=np.array(days)[np.argsort(v.daily(full,days))[-k:]]
            tests.append(dict(strategy=name,test=f'remove_{k}_days',**metrics([z for z in full if z['day'] not in omit])))
    f=pd.DataFrame(tests)
    save('slippage_stress_test',f[f.test=='slip'])
    save('execution_delay_stress_test',f[f.test!='slip'])
    return f

def mc(name,rows,method):
    rng=np.random.default_rng(SEED)
    daily=method=='day_blocks'
    if daily:
        y=path(rows)
        net=v.daily(rows,days)
        offset=np.r_[0,net.cumsum()[:-1]]
        marks=y['equity'].reshape(-1,375)-offset[:,None]
        need=y['cash_used'].reshape(-1,375).max(axis=1)+offset
        blocks=[[z['net'] for z in sorted(rows,key=lambda z:z['exit']) if z['day']==day] for day in days]
    else:
        net=np.array([z['net'] for z in rows])
        need=np.array([z['cost']+z['entryfee'] for z in rows])
        blocks=[[n] for n in net]
        marks=[]
        for z in rows:
            a=lookup[z['key']]
            marks.append(np.r_[(a.open[:z['j']]-z['buy'])*z['quantity']-z['entryfee'],z['net']])
        lengths=np.array(list(map(len,marks)))
        marks=np.stack([np.pad(x,(0,max(lengths)-len(x)),mode='edge') for x in marks])
    n=len(net)
    picks=rng.integers(n,size=(10000,n)) if daily else rng.random((10000,n)).argsort(axis=1)
    before=np.cumsum(net[picks],axis=1)-net[picks]
    required=np.max(need[picks]-before,axis=1)
    finish=net[picks].sum(axis=1)
    dd,water=[],[]
    for k in range(0,10000,100):
        idx=picks[k:k+100]
        mark=(marks[idx]+before[k:k+100,:,None]).reshape(len(idx),-1)
        high=np.maximum.accumulate(np.maximum(0,mark),axis=1)
        decline=high-mark
        dd.extend(decline.max(axis=1))
        if daily:
            ticks=np.arange(1,mark.shape[1]+1,dtype='int32')
        else:
            ticks=np.cumsum((np.arange(marks.shape[1])<lengths[idx,None]).reshape(len(idx),-1),axis=1,dtype='int32')
        elapsed=ticks-np.maximum.accumulate(np.where(decline<1e-7,ticks,0),axis=1)
        water.extend(elapsed.max(axis=1))
    runs=[]
    for order_ in picks:
        vals=[x for j in order_ for x in blocks[j]]
        runs.append((v.streak(vals),streakloss(vals)))
    df=pd.DataFrame(dict(drawdown=dd,underwater=water,required=required,ending=finish,
        loss_streak=[x[0] for x in runs],worst_run=[x[1] for x in runs]))
    result=df.quantile([.5,.75,.9,.95,.99]).reset_index(names='quantile')
    result['strategy']=name
    result['method']=method
    result['negative_frequency']=np.mean(finish<0)
    for c in CASH: result[f'insufficient_{c}']=np.mean(required>c)
    return result,np.sort(dd)

def investigate():
    prior=pd.read_csv(V2/'protective_stop_results.csv')
    prior['lower_mtm']=prior.mtm_dd<42071.769
    prior['top_three_intact']=prior.large_retention>=99.999
    prior['retained90']=prior.net_retained_pct>=90
    prior['both_months_worse']=(prior.nov<77952.31)&(prior.dec<58020.84)
    prior['fill_rule']='min(open,stop) before adverse slippage for premium stops, next open for underlying'
    save('previous_stop_research_audit',prior)
    archive=pd.read_csv(V2/'full_chronological_replay.csv')
    reference={}
    outputs=[]
    for name,file in [(A,'baseline_reconciliation'),(B,'v2_reconciliation')]:
        rows=reference[name]=replay(name)[0]
        old=archive[archive.strategy==name].set_index('key')
        assert len(rows)==len(old)==34
        for z in rows:
            r=old.loc[z['key']]
            assert z['symbol']==r.symbol and str(z['exit'])==r.exit and z['quantity']==r.quantity
            assert abs(z['net']-r.net)<.005 and abs(z['entryfee']+z['exitfee']-r.charges)<.005
            z['recorded']=r.net
            z['difference']=z['net']-r.net
        save(file,rows)
        outputs.append(forensic(name,rows))
    frames,timelines,episodes_,parts,summaries=zip(*outputs)
    save('minute_by_minute_mtm',pd.concat(frames))
    save('maximum_drawdown_timeline',pd.concat(timelines))
    save('top_10_drawdown_episodes',pd.concat(episodes_))
    save('maximum_drawdown_forensics',sum(parts,[]))
    save('drawdown_distribution',summaries)
    trades,seven,pair=analyze(reference[A],reference[B])
    cap,sc=capital_tests()
    board=risk(reference)
    best=[board[(board.family==family)&(board.affected_days>0)].index[0] for family in ['stop','daily','combined']]
    comparison=board.loc[[A,B,S,*best]]
    save('final_comparison',comparison)
    tests=stress(list(dict.fromkeys(STRESS+best)))
    return reference,frames,timelines,episodes_,summaries,trades,seven,pair,cap,sc,board,comparison,tests

def paper(folder,candles,day,quotes=None):
    """Append one completed archive session. Quotes are recorded IST events, no broker access."""
    manifest=json.loads((folder/'validation_manifest.json').read_text())
    if manifest['sources']!=freeze()['sources']: raise ValueError('Source or reference data changed')
    if day<=date(2026,12,26): raise ValueError('Development dates excluded')
    history=folder/'forward'
    history.mkdir(exist_ok=True)
    prior=sorted(history.glob('????-??-??.json'))
    if prior and prior[-1].stem>=str(day): raise ValueError('Append dates in increasing order')
    frozen=manifest['forward']
    balances={key:manifest['capital'] for key in frozen}
    counts={key:0 for key in frozen}
    for f in prior:
        for row in json.loads(f.read_text())['trades']:
            balances[row['strategy']]+=row['net']
            counts[row['strategy']]+=1
    record=paper_session(candles,day,quotes,manifest,balances,counts)
    with (history/(str(day)+'.json')).open('x',encoding='utf8') as file:
        json.dump(record,file,default=str,indent=2)
    print('Paper session recorded',day,counts)

def paper_session(candles,day,quotes,manifest,balances,counts):
    frozen=manifest['forward']
    quotes_by=defaultdict(list)
    if quotes:
        for r in v.v._read_csv(quotes):
            when=datetime.fromisoformat(r['timestamp'])
            if when.tzinfo: raise ValueError('Use local IST timestamps without timezone suffix')
            quotes_by[r['symbol']].append((when,float(r['bid']),float(r['ask'])))
        for seq in quotes_by.values(): seq.sort()
    def fill(sym,t,buy,fallback):
        for ts,bid,ask in quotes_by[sym]:
            if t<=ts<t+MIN and 0<bid<=ask:
                return (ask if buy else bid),ts,(ts-t).total_seconds()*1000
        return fallback,None,None
    data=v.v.load_replay_data(candles,v.p.DEFAULT_INSTRUMENT_MASTER,date(2026,12,21),day)
    if not any(d==day and ok for d,path,ok in data.sessions): raise ValueError('No completed archive')
    candidates=[]
    rejected=[]
    for idx in ('NIFTY','SENSEX'):
        market=v.p.build_market_data(data,idx)
        bars,ind,dirs=v.p._session_rows(market,day)
        if len(bars)!=75 or (idx,day) not in data.pivots or market.offsets_by_date[day]<50:
            raise ValueError('Incomplete session or insufficient prior-session context')
        for i,b in enumerate(bars):
            t=v.stamp(b['timestamp'])
            if not v.k.ENTRY_START<=t.time()<v.k.ENTRY_CUTOFF: continue
            side,_=v.p._generate_entry(data=data,market=market,parent=v.parent,variant=v.variant,
                session_date=day,timestamp=t,local_index=i,absolute_index=market.offsets_by_date[day]+i,
                bars=bars,directions=dirs,active_setup={})
            if not side:
                rejected.append(dict(time=t,index=idx,reason='entry conditions',strategy='all'))
                continue
            pick=v.p.select_option_contract(index=idx,side=side,signal_time=t,spot_close=float(b['close']),
                options_by_time=data.options_by_time,selection_mode='kingmaker')
            if not pick:
                rejected.append(dict(time=t,index=idx,reason='missing selection',strategy='all'))
                continue
            end=t.replace(hour=15,minute=20)
            flip=next((item.timestamp for item in ind[i+1:] if v.k.exit_reason(side,item)),end)
            candidates.append((t,idx,pick[0],min(end,flip)))
    trades=[]
    milestones=[]
    for name in frozen:
        active={}
        for t,idx,opt,end in sorted(candidates):
            for key,z in list(active.items()):
                if z['exit']<=t:
                    balances[name]+=z['debit']+z['net']
                    del active[key]
            sym=opt['symbol']
            if idx in active or any(z['strategy']==name and z['index']==idx and z['exit']==t for z in trades):
                rejected.append(dict(strategy=name,time=t,index=idx,symbol=sym,reason='occupied or exit candle'))
                continue
            bars={v.stamp(x['timestamp']):x for x in data.rows_by_symbol[idx,sym]
                  if x['timestamp'][:10]==str(day) and not int(x.get('partial') or 0)}
            if t not in bars:
                rejected.append(dict(strategy=name,time=t,index=idx,symbol=sym,reason='missing entry'))
                continue
            q=int(float(opt['lot_size']))*2
            raw,ts,lat=fill(sym,t,True,float(bars[t]['open']))
            buy=v.p._slippage_price(raw,.0025,is_buy=True)
            entryfee=v.fee(idx,buy,q,True)
            debit=buy*q+entryfee
            if q<=0 or buy<=0: raise ValueError('Invalid contract')
            if debit>balances[name]:
                rejected.append(dict(strategy=name,time=t,index=idx,symbol=sym,reason='cash'))
                continue
            balances[name]-=debit
            high=0
            armed=False
            stop=0
            if name=='V2_stop_6000': stop=math.ceil((buy-6000/q)*20-1e-9)/20
            now=t
            while True:
                if now not in bars: raise ValueError(f'Cannot audit open position {sym} {now}')
                bar=bars[now]
                price=float(bar['open'])
                if now==end:
                    why='squareoff' if now.time()==v.k.FORCE_EXIT_TIME else 'SuperTrend'
                    break
                if stop and price<=stop and now>t:
                    why='gap'
                    break
                if stop and float(bar['low'])<=stop:
                    # No quote may precede an unobserved intrabar touch.
                    bid=next(((dt,b) for dt,b,ask in quotes_by[sym] if now<=dt<now+MIN and
                              (ts is None or dt>ts) and 0<b<=stop and b<=ask),None)
                    price=stop
                    why='intrabar'
                    break
                high=max(high,float(bar['high']))
                now+=MIN
                if name!=A and (now-t)>=180*MIN and float(bar['close'])>buy: armed=True
                if armed: stop=max(stop,high*.8)
            if why=='intrabar':
                xt,raw=(bid if bid else (None,price))
                delay=None
            else:
                raw,xt,delay=fill(sym,now,False,price)
            sell=v.sell(raw,.0025)
            net=round((sell-buy)*q-entryfee-v.fee(idx,sell,q,False),2)
            z=dict(strategy=name,index=idx,symbol=sym,entry=t,exit=now,buy=buy,sell=sell,quantity=q,
                entry_quote=ts,exit_quote=xt,entry_latency_ms=lat,exit_latency_ms=delay,reason=why,debit=debit,net=net)
            trades.append(z)
            active[idx]=z
            counts[name]+=1
            if counts[name] in manifest['checkpoints']: milestones.append([name,counts[name]])
    record=dict(day=day,trades=trades,rejected=rejected,counts=counts,checkpoints=milestones,
        inputs={path.name:digest(path) for d,path,ok in data.sessions},quotes=digest(quotes) if quotes else None)
    return record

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
        color=['#176f86','#d35526','#6255ab','#956e1a'][j]
        svg.append(f'<text x="{112+222*j}" y="78" fill="{color}">{escape(label)}</text>')
        pts=[(px(x),py(y)) for x,y in zip(xs,ys)]
        path=' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{path}"/>')
        if len(pts)<100: svg.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>' for x,y in pts)
    (OUT/'charts'/(name+'.svg')).write_text(''.join(svg)+'</svg>',encoding='utf8')

def charts(reference,frames,timelines,trades,seven,pair,board,dist):
    (OUT/'charts').mkdir(exist_ok=True)
    tags=['Original','V2']
    def curves(fs,col): return {tag:(np.arange(len(frame)),frame[col]) for tag,frame in zip(tags,fs)}
    chart('equity','Portfolio P&L in INR by archived minute',curves(frames,'equity'))
    chart('original_mtm','Original realized and marked P&L by minute',{z:(np.arange(len(clock)),frames[0][z]) for z in ['equity','realized','liquidatable']})
    chart('drawdown','Drawdown in INR by archived minute',curves(frames,'drawdown'))
    chart('timeline','Maximum episode in INR from Dec 8 11:32 to Dec 17 09:33 IST',curves(timelines,'equity'))
    chart('capital','Purchase cost including buy fees by minute',curves(frames,'capital'))
    chart('mae','Adverse excursion INR by trade percentile',{tag:(np.linspace(0,100,len(g)),np.sort(g.mae)) for tag,g in [('Winners',trades[trades.net>0]),('Losers',trades[trades.net<0])]})
    for col in ['net','mtm_dd']:
        chart('protect_'+col,'Planned stop INR vs '+col+' INR',{tag:(MONEY,[board.loc[f'{tag}_stop_{m}',col] for m in MONEY]) for tag in ['P2','V2']})
    chart('daily','Daily net INR by archived session ordinal',{tag:(np.arange(1,len(days)+1),pair[key]) for tag,key in zip(tags,['original','v2'])})
    chart('seven','V2 improvement INR by affected trade in time order',{'Difference':(range(1,8),seven.delta)})
    chart('resampled','Day-block drawdown INR by percentile',{tag:(np.linspace(0,100,len(d)),d) for tag,d in zip(tags,dist)})
    def ratio(rows,m): return metrics([z for z in rows if z['entry'].month==m])['ratio']
    chart('monthly','Monthly net / MTM drawdown by month',{tag:([11,12],[ratio(rows,m) for m in [11,12]]) for tag,rows in zip(tags,reference.values())})

def report(results,mcdata):
    reference,frames,timelines,ep,summary,trades,seven,pair,cap,sc,board,comparison,tests=results
    tab=lambda df,cols:v.table(df,cols.split())
    capitals=sc[(sc.lots==2)&sc.cash.isin([20000,50000,100000])]
    changed=pair[pair.delta>.005].sort_values('delta',ascending=False)
    s=tests[(tests.strategy.isin(comparison.strategy))&(((tests.test=='slip')&(tests.pct==1.5))|tests.test.isin(['delay1','delay2']))]
    dist=mcdata[(mcdata.method=='day_blocks')&mcdata['quantile'].isin([.5,.95])]
    text=f"""# Kingmaker Phase 3 | Portfolio risk and paper validation

**Independent validation pending.** This is a historical simulation. No risk configuration met all primary objectives. The strongest apparent giveback result has one fill unsupported by reported volume. Keep the original and V2 as controls, with a separate V2 ₹6,000 stop paper account to measure sensitivity to re-entry.

## 1–5. Forensic reconstruction

Both portfolios declined ₹42,071.769 from 8 December 2026 at 11:32 IST to 16 December at 09:27 IST, then first regained the high on 17 December at 09:33. The values are P&L above initial cash. Using three decimals avoids a paisa discrepancy from rounding endpoints.

| Portfolio | Peak | Trough | Difference |
|---|---:|---:|---:|
| Phase 2 | 124,238.485 | 82,166.716 | 42,071.769 |
| V2 | 133,762.365 | 91,690.596 | 42,071.769 |

| Contribution to decline | NIFTY | SENSEX | Total INR |
|---|---:|---:|---:|
| Dec 8 calls gave back gains before closing at 12:05 | 10,297.885 | 13,523.570 | 23,821.455 |
| Dec 14 puts lost money from 12:15 to 12:40 | 7,422.070 | 8,091.230 | 15,513.300 |
| Dec 16 puts marked below entry at trough | 2,302.860 | 434.154 | 2,737.014 |
| Total | 20,022.815 | 22,048.954 | 42,071.769 |

The largest contribution was surrendered open profit (56.62%). SENSEX contributed slightly more. Calls contributed ₹23,821.455 and puts ₹18,250.314. None of the six contracts was on expiry day. On Dec 8 the calls were already up ₹48,510.325 at the peak and still closed up ₹24,688.87. In ledger terms realized P&L **rose** ₹9,175.57 while open P&L fell ₹51,247.339. ₹528.25 in new fees is already included. The equivalent decline before those fees was ₹41,543.519, including price slippage and ledger rounding. Do not add fees or giveback again.

The first four positions closed before 180 minutes. The Dec 16 positions were only seven and two minutes old at the trough. Their gates opened later at 12:20 and 12:25. V2 had no active trail during the decline. The two portfolios differed by a constant ₹9,523.88 through this episode.

Peak to trough spans five archived dates, three with affected positions. Recovery spans six archived dates from peak, 1,756 scheduled minute slots, including 381 after the trough across two sessions. Dec 9 was incomplete. Dec 10–11 were absent from the original session set. These are archived schedule counts, not verified continuous live trading minutes. Both portfolios fell below their starting balances elsewhere, by up to ₹29,606.20 and ₹23,540.02 respectively. No overnight positions were held.

V2 uses minute opens, slipped entry and entry fees for open legs, and realized net at the exit minute, including any intrabar stop in that bucket. Estimated liquidation subtracts sell fees and slippage separately. Minute-close DD was ₹42,006.77 for both. The adverse envelope was ₹43,510.27 using prior or current opening highs of portfolio equity against summed active option lows. Concurrent lows need not have coincided. No intrabar high/low order is inferred. Percentages in the forensic files use each historical cash minimum. General replay uses ₹300,000. Closed drawdown processes fills in exit order, ties in entry order. Episodes begin at the last high and end on recovery or archive end. Zero-trade dates count in rolling windows.

## 6–8. Breathing room and protection

Five of 22 eventual winners had marked adverse excursions above ₹5,000, two above ₹6,000 and one above ₹10,000. A gross price stop differs from MAE including entry charges. Fixed-entry ₹6,000 stops affected two winners and six losers, costing ₹10,344.27 net. With chronological V2 replay, two additional trades contributed ₹12,252.52. The resulting ₹149,690.93 and worst loss ₹6,186.90 illustrate overshoot and dependence on re-entry. MTM DD remained ₹38,922.15.

V2 had already tested 8 premium, 5 ATR and one swing stop on fixed entries. Seven lowered MTM DD, eleven retained the top three winners and eight retained 90% of original net. One underperformed in both months. See previous_stop_research_audit.csv for intersections. Premium stops used the worse of stop and gap open. Monetary and portfolio limits required new replays.

Daily A blocks fresh entries on realized losses and earned ₹113,168.97–147,782.68. B checks completed minute marks and flattens on the next open, earning ₹67,626.16–147,065.85. C arms at ₹10,000 daily gains and exits on ₹5,000 or ₹10,000 giveback. The ₹5,000 model earned ₹159,364.48 on either base. Its ₹25,594.60 MTM and ₹15,513.30 closed drawdowns both missed target, with one volume flag. These are minute-close thresholds before hypothetical liquidation costs. Counters reset daily. Combined tests pair ₹5,000 or ₹7,500 stops with a ₹10,000 B limit. The same-index position stays reserved through its exit candle.

## 9. Concentration

The seven changes gained ₹11,809.53. Best single trade ₹{seven.delta.max():,.2f} ({100*seven.delta.max()/11809.53:.2f}%). Best date {changed.iloc[0].day} supplied {changed.iloc[0].share_pct:.2f}%. Excluding it leaves ₹{changed.delta.iloc[1:].sum():,.2f}, excluding two leaves ₹{changed.delta.iloc[2:].sum():,.2f}. Earlier arming at 150 minutes hurt four trades by ₹30,542.81 collectively. A 15% width hurt six by ₹42,325.76. Removing the gate cost ₹15,264.46 versus V2. The original 471-row search makes the observed advantage selection-sensitive.

{tab(changed,'day original v2 delta share_pct')}

## 10–12. Cash needed

Purchase costs use the historical lot lookup and slipped buys. Cash is debited with entry fees, and net sale proceeds become available at exit. Required cash is the maximum cumulative cash deficit rounded up to a paisa. Same-time signals process NIFTY first. Each affordable portfolio continues to evaluate new signals. Rejected counts include later qualifying signals. One-lot fees are recomputed. Historical minima omit settlement delays, depth constraints and future loss buffers.

{tab(cap,'strategy lots min_purchase mean_purchase median_purchase max_purchase capital_peak realized_deficit fees required')}

{tab(capitals,'strategy cash trades rejected net mtm_dd dd_pct_peak lowest_equity all_entries')}

## 13–16. Stress, robustness and validation

{tab(s,'strategy test pct net pf mtm_dd closed_dd required')}

Delay shifts entries and intended exits by one or two minutes, capped at square-off. A missing intended exit print is skipped for the next open except mandatory square-off. The gap shock caps triggered stop fills at 95% of stop before slippage. The higher cost case multiplies modeled charges by 1.5. Removal scenarios delete realized contributions without replacement trades. Stress cases are separate counterfactuals. Quote history, market impact and queue priority are unknown.

Neither strategy has demonstrated superior forward robustness. V2 earned more but retained the full peak-to-trough loss. Freeze both and monitor the V2 monetary stop separately. Collect timestamped depth, spread, actual fills, latency, slippage, dated instrument masters, settlement constraints, complete sessions and independent performance across regimes before assessing deployment. No live suitability follows from this study.

### Resampling

{tab(dist,'strategy quantile drawdown loss_streak worst_run underwater ending negative_frequency insufficient_100000')}

10,000 paths per strategy and method, seed {SEED}. Day blocks preserve both indices and minute marks within 26 archive dates including inactive days. Trade permutations concatenate isolated paths without overlaps. Underwater counts consecutive below-high marks. Worst run is the sum of consecutive losing fills in absolute INR. Insufficiency means the unconstrained path would exceed the starting budget. Frequencies use fractions. Only 34 trades and 17 active dates underpin these diagnostics. Resampling can break serial dependence and cannot model unseen regimes or estimate dependable future probabilities.

## Final comparison

{tab(comparison,'strategy trades net nov dec win_rate pf closed_dd mtm_dd largest_loss loss_streak worst_day')}

{tab(comparison,'strategy expectancy avg_win avg_loss ratio v2_retained mtm_reduction required volume_flags')}

Ranked changed portfolios by retention of at least 90% of V2 with lower MTM drawdown, then net divided by MTM drawdown. {int(board.all_primary.sum())} of {len(board)} met all primary targets before stress. Two lots throughout except explicit affordability scenarios. Monetary thresholds are gross option moves rounded up to a valid tick. Family tick fallback is identified where expired symbols are absent. Brokerage, taxes and exchange costs use Phase 2's historical helper. Unsupported minute-volume fills are flagged, never guaranteed.

## File conventions

Trade observations use minute opens net of entry charges. MAE/MFE use lows/highs before the execution minute. Pre-peak lows exclude the peak candle. Sustained profit means all remaining open marks positive. Tag A means negative first minute, B positive before loss, C within 3% for first 15 minutes, D adverse spot movement by 15 minutes or earlier exit as a failed-breakout proxy, E a one-minute fall exceeding 5% of purchase, F over 55% negative increments over at least 30 minutes. Tags can overlap and attribute no Greeks. Later recovery compares completed closes against their previous maximum. The forward runner reads local complete sessions only. See FORWARD.md.
"""
    (OUT/'KINGMAKER_PHASE3_RISK_REPORT.md').write_text(text,encoding='utf8')

def run(data=None):
    global OUT
    OUT=DATA/datetime.now().strftime('kingmaker_phase3_risk_%Y%m%d_%H%M%S')
    OUT.mkdir()
    print(OUT,flush=True)
    manifest=freeze()
    (OUT/'validation_manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    setup(data if data is not None else prepare())
    results=investigate()
    reference,frames,timelines,ep,summary,trades,seven,pair,cap,sc,board,comparison,tests=results
    # Historical smoke check. Never append this session to forward accounts.
    control=paper_session(DATA/'candles',date(2026,12,24),None,manifest,
        dict.fromkeys(manifest['forward'],300000),dict.fromkeys(manifest['forward'],0))
    for tag in manifest['forward']:
        observed=[(z['symbol'],z['exit'],z['net']) for z in control['trades'] if z['strategy']==tag]
        expected=[(z['symbol'],z['exit'],z['net']) for z in replay(**RULES[tag])[0] if z['day']=='2026-12-24']
        assert observed==expected,(observed,expected)
    save('development_runner_check',control['trades'])
    samples=[]
    distributions=[]
    for name in [A,B]:
        for method in ['day_blocks','trade_permutation']:
            sample,drawdowns=mc(name,reference[name],method)
            samples.append(sample)
            if method=='day_blocks': distributions.append(drawdowns)
    mcdata=pd.concat(samples)
    save('monte_carlo_summary',mcdata)
    charts(reference,frames,timelines,trades,seven,pair,board,distributions)
    report(results,mcdata)
    sources=[]
    for directory in [v.prev,V2,DATA/'phase2_strategy_optimization',DATA/'phase2_strategy_optimization_dec21_23']:
        for file in directory.glob('*'):
            if file.suffix in ['.md','.csv','.json']:
                sources.append(dict(file=str(file.relative_to(ROOT)),sha256=digest(file)))
    save('prior_sources',sources)
    files=[]
    for path in itertools.chain(DATA.rglob('*1minute_????????.csv'),DATA.rglob('one_minute_????????.csv')):
        label=path.stem[-8:]
        if label.isdigit():
            files.append(dict(file=str(path.relative_to(ROOT)),date=label,
                eligibility='development or prior history' if label<='20261226' else 'requires untouched provenance'))
    save('session_inventory',files)
    save('out_of_sample_results',[dict(strategy=name,status='Independent validation pending',fresh_trades=0) for name in manifest['forward']])
    (OUT/'FORWARD.md').write_text(f"""# Append-only paper validation

From the project folder, after collecting a new complete session, run

    python -B kingmaker_phase3_risk_research.py --forward data/{OUT.name} --day YYYY-MM-DD --candles data/candles

Supply optional --quotes FILE.csv with timestamp,symbol,bid,ask columns using local IST without timezone suffix. Capture live quotes externally. This module never connects to a broker. Use the first valid quote in the execution minute, ask for buys and bid for sells, retaining modeled slippage. Intrabar stop quotes must cross the trigger. Unknown trigger latency stays blank. Without a quote, fills are labeled by blank quote timestamps and use bar proxies. Reported milliseconds measure quote offset from the intended open, excluding broker routing.

Keep original December 21 onward warm-up files and all subsequent sessions in the input folder. Pass each untouched session once in date order. Keep the frozen source and master available. Changed files require a separately versioned validation cohort. Each fresh date creates an exclusive JSON ledger in forward with decisions, balances recoverable from net fills, trade counts, input hashes and checkpoints at 25, 50, 75 and 100 trades. Checkpoints are monitoring events only. Incomplete open-position data aborts the session. No orders are sent.
""",encoding='utf8')
    print('Finished',OUT,flush=True)
    return OUT

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--forward',type=Path)
    parser.add_argument('--candles',type=Path,default=DATA/'candles')
    parser.add_argument('--day',type=date.fromisoformat)
    parser.add_argument('--quotes',type=Path)
    args=parser.parse_args()
    if args.forward:
        if not args.day: parser.error('--day required')
        paper(args.forward,args.candles,args.day,args.quotes)
    else:
        run()
