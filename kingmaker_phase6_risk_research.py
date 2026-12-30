"""Offline Phase 6. Run with the project virtual environment and -B."""
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from collections import defaultdict
import hashlib,json,math,copy
import numpy as np
import pandas as pd
import kingmaker_phase5_combination_research as f
p,v,M=f.p,f.v,f.M
base=p.DATA/'kingmaker_phase5_combination_20261226_020420'
out=p.DATA/f.localnow().strftime('kingmaker_phase6_%Y%m%d_%H%M%S_%f')
def save(file,rows):
    pd.DataFrame(rows).to_csv(out/(file+'.csv'),index=False,float_format='%.7f')
def hashes():
    paths=list(f.ROOT.glob('*.py'))+list((f.ROOT/'adaptive_paper_v2').glob('*.py'))
    return {str(x.relative_to(f.ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}

fee=lru_cache(250000)(v.fee)
def up(price,tick):
    return round(math.ceil(price/tick-1e-8)*tick,6)
def breakeven(z):
    q=z['quantity']
    price=z['buy']
    for _ in range(5):
        price=(z['buy']+(z['entryfee']+fee(z['index'],price,q,False))/q)/(1-z['rate'])
    return up(price,z['tick'])

def level(z,peak,c):
    b=z['buy']
    gain=(peak/b-1)*100+1e-8
    candidates=[(0,'')]
    if 'fixed' in c: candidates.append((b*(1-c['fixed']/100),'fixed'))
    if gain>=c.get('arm',math.inf):
        if 'trail' in c: candidates.append((peak*(1-c['trail']/100),'trail'))
        else:
            lock=c.get('lock',0)
            candidates.append((z['be'] if lock=='cost' else b*(1+lock/100),'lock'))
    if c.get('prog') and gain>=15:
        candidates.append((max([z['be']]+[b*(1+k/100) for t,k in [(25,10),(40,20),(60,35),(100,60)] if gain>=t]),'progressive'))
    price,kind=max(candidates)
    return up(price,z['tick']),kind

def valid(x):
    return np.isfinite(x) and x>0

def plan(a,lots,c,r,delay):
    # Independent first passage schedule. Portfolio state sees fills only as they occur.
    i=delay
    if not valid(a.open[i]): return
    z=p.order(a,p.A,lots=lots,r=r,delay=delay)
    if c.get('ticks'):
        z['buy']=up(z['buy'],a.tick)
        z['entryfee']=fee(a.idx,z['buy'],z['quantity'],True)
        z['cost']=z['buy']*z['quantity']
    z.update(lots=lots,be=breakeven(z),signal=a.t)
    act,j=f.rule_times(a,z['buy'],i,c.get('pct',40),c.get('n',5))
    if c.get('fixed_confirm') and act is not None:
        n=c['n']
        j=next((int(h) for h in a.bars[5][0] if h>=act and max(5,n)<h-i and h<a.b
                and max(a.high[h-n:h])<max(a.high[i:h]) and a.close[h-1]<a.close[h-6]),None)
    z['d_activation']=a.times[act] if act is not None else None
    decision=j if j is not None else a.b
    why='D' if j is not None else ('SuperTrend' if a.b+a.start<365 else 'squareoff')
    if any(k in c for k in ('fixed','arm','prog')):
        peak=0
        for h in range(i,decision):
            stop,kind=level(z,peak,c)
            if stop and a.low[h]<=stop:
                # Already armed at the open. A later touch is only known at bar close.
                decision=h if h>i and a.open[h]<=stop else h+1
                why=kind
                z['stop']=stop
                break
            peak=max(peak,a.high[h])
    finish=decision+delay
    settle(z,a,finish,why,c)
    return z

def settle(z,a,j,reason,c):
    if j>=len(a.times):
        t=a.e+j*M
        bar=a.candles.get(t)
        if not bar or not valid(float(bar['open'])): raise ValueError(('unfilled',a.sym,t))
        # Extend only for delayed liquidation, using observed post-15:20 bars.
        extend(a,j)
    raw=float(a.open[j])
    assert valid(raw)
    p.close(z,j,raw,reason)
    if c.get('ticks'):
        sell=round(math.floor(z['sell']/a.tick+1e-8)*a.tick,6)
        z.update(sell=sell,exitfee=fee(a.idx,sell,z['quantity'],False))
        z['net']=round((sell-z['buy'])*z['quantity']-z['entryfee']-z['exitfee'],2)
    if z.get('d_activation') and z['d_activation']>z['exit']: z['d_activation']=None
    if reason=='daily': z['stop']=None

def extend(a,j):
    for h in range(len(a.times),j+1):
        t=a.e+h*M
        bar=a.candles[t]
        a.times.append(t)
        for field in ('open','high','low','close','volume'):
            setattr(a,field,np.append(getattr(a,field),float(bar[field])))

def liquidation(z,m):
    a=p.lookup[z['key']]
    px=v.sell(a.close[m-a.start-1],z['rate'])
    return (px-z['buy'])*z['quantity']-z['entryfee']-fee(a.idx,px,z['quantity'],False)

def strength(a):
    return (-a.sign*(float(a.initial.rsi)-50),a.idx)

def run(c,r=.0025,delay=0,cash=300000):
    mode=c.get('mode','A')
    rows,breaches,skips=[],[],defaultdict(int)
    risk='limit' in c or 'give' in c
    for d in p.days:
        live={}
        queue=defaultdict(list)
        seen=set()
        halted=False
        peak=real=0
        event=None
        for m in range(368):
            if risk and not halted and live:
                mark=real+sum(liquidation(z,m) for z in live.values())
                peak=max(peak,mark)
                floor=-c.get('limit',math.inf)
                if 'give' in c and peak>=c['threshold']: floor=peak*(1-c['give']/100)
                if mark<=floor:
                    halted=True
                    event=dict(day=d,time=p.starts[d]+m*M,mark=mark,peak=peak,floor=floor)
                    for z in live.values():
                        a=p.lookup[z['key']]
                        if m+delay<z['finish']: settle(z,a,m+delay-a.start,'daily',c)
            gone=set()
            for idx,z in list(live.items()):
                if z['finish']==m:
                    real+=z['net']
                    cash+=z['cost']+z['entryfee']+z['net']
                    gone.add(idx)
                    del live[idx]
            if risk and not halted and gone and not live:
                peak=max(peak,real)
                floor=-c.get('limit',math.inf)
                if 'give' in c and peak>=c['threshold']: floor=peak*(1-c['give']/100)
                if real<=floor:
                    halted=True
                    event=dict(day=d,time=p.starts[d]+m*M,mark=real,peak=peak,floor=floor)
            if halted: continue
            signals=p.signals[d,m]
            if mode=='J' and len(signals)>1: signals=sorted(signals,key=strength)[:1]
            for a in signals:
                if a.idx in live or a.idx in gone: continue
                if mode in ('B','G','C') and live: continue
                if mode=='C' and seen or mode=='D' and a.idx in seen: continue
                if mode in ('NIFTY','SENSEX') and a.idx!=mode: continue
                if mode=='I' and any(z['side']==a.side for z in live.values()): continue
                lots=1 if mode=='H' and (len(signals)>1 or live) else 2
                if mode=='H' and sum(z['lots'] for z in live.values())+lots>2: continue
                if str(a.expiry)[:10]==d:
                    ex=c.get('expiry')
                    if ex in ('all',a.idx): continue
                    if ex=='half': lots=1
                    if ex=='next':
                        if a.key not in alt:
                            skips['missing_next']+=1
                            continue
                        a=alt[a.key]
                queue[m+delay].append((a,lots))
            for a,lots in queue.pop(m,[]):
                if mode in ('B','G','C') and (live or mode=='C' and seen): continue
                if mode=='I' and any(z['side']==a.side for z in live.values()): continue
                z=plan(a,lots,c,r,delay)
                if not z: continue
                debit=z['cost']+z['entryfee']
                if debit>cash:
                    skips['cash']+=1
                    continue
                cash-=debit
                seen.add(a.idx)
                live[a.idx]=z
                rows.append(z)
            assert cash>=-1e-6
        assert not live
        if event: breaches.append(dict(event,actual=real,overshoot=max(0,event['floor']-real)))
    return rows,breaches,skips

def configs():
    groups={}
    groups['rule_d_threshold_results']={f'D{x}_{n}':dict(pct=x,n=n) for x in [10,15,20,25,30,35,40,45,50] for n in [2,3,5,7,10]}
    groups['breakeven_results']={f'BE{x}_{k}':dict(arm=x,lock=k) for x in [10,15,20,25,30] for k in [0,'cost',2,5,10]}
    groups['premium_stop_results']={f'S{x}':dict(fixed=x) for x in [5,7.5,10,12.5,15,17.5,20,25]}
    groups['trailing_stop_results']={f'T{x}_{k}':dict(arm=x,trail=k) for x in [15,20,25,30,40] for k in [5,8,10,12,15,20]}
    groups['trailing_stop_results']['progressive']=dict(prog=True)
    groups['correlated_exposure_results']={'Exposure_'+x:dict(mode=y) for x,y in zip('ABCDEFGHIJ',['A','B','C','D','NIFTY','SENSEX','G','H','I','J'])}
    groups['daily_risk_results']={f'Loss{x}':dict(limit=x) for x in [3000,5000,7500,10000,12500,15000]}
    groups['daily_risk_results'].update({f'Gain{x}_{k}':dict(threshold=x,give=k) for x in [5000,10000,15000,20000] for k in [20,30,40,50]})
    groups['expiry_analysis']={'Expiry_'+x:dict(expiry=x) for x in ['all','SENSEX','NIFTY','half']}
    d,b,s,l,g,o=dict(pct=25),dict(arm=15),dict(fixed=15),dict(limit=10000),dict(mode='B'),dict(mode='C')
    combos=[dict(pct=20),d,dict(pct=30),b,s,l,g,dict(expiry='all'),d|b,d|s,d|l,d|g,d|b|l,d|b|g,o,d|o,d|b|s|l]
    groups['combination_leaderboard']={'P6':{},**{'P6-'+x:y for x,y in zip('ABCDEFGHIJKLMNOPQ',combos)}}
    return groups

def daily(rows):
    m=defaultdict(float)
    for z in rows: m[z['day']]+=z['net']
    return np.array([round(m[d],2) for d in p.days])

def enrich(rows):
    for z in rows:
        a=p.lookup[z['key']]
        i,j=z['i'],z['j']
        buy,q=z['buy'],z['quantity']
        highs=np.r_[a.high[i:j],z['raw']]
        lows=np.r_[a.low[i:j],z['raw']]
        h,l=highs.max(),lows.min()
        def mark(x):
            px=v.sell(x,z['rate'])
            return (px-buy)*q-z['entryfee']-fee(a.idx,px,q,False)
        best,worst=mark(h),mark(l)
        overlap=sum(max(0,(min(z['exit'],w['exit'])-max(z['entry'],w['entry']))/M) for w in rows if w!=z)
        z.update(mfe_pct=100*(h/buy-1),mae_pct=100*(l/buy-1),max_net=best,min_net=worst,
            peak_at=z['entry']+int(highs.argmax())*M,time_to_peak=highs.argmax(),after_peak=j-i-highs.argmax(),
            giveback=best-z['net'],giveback_pct=100*(best-z['net'])/best if best>0 else None,
            overlap_minutes=overlap,simultaneous=overlap>0,expiry_day=z['dte']==0,
            gross=(z['sell']-buy)*q,charges=z['entryfee']+z['exitfee'],deployed=z['cost']+z['entryfee'],
            slippage=(buy-a.open[i]+z['raw']-z['sell'])*q,entry_raw=a.open[i],raw_high=h,raw_low=l)
    return rows

def ratio(x,y):
    return x/y if y else (np.inf if x>0 else 0)
def avg(a):
    return float(np.mean(a)) if len(a) else 0
def pf(x):
    return ratio(x[x>0].sum(),-x[x<0].sum())
def metrics(name,rows):
    y=daily(rows)
    x=np.array([z['net'] for z in sorted(rows,key=lambda z:z['exit'])])
    active=len(set(z['day'] for z in rows))
    w=y[y>0];l=y[y<0]
    path=p.path(rows)
    dd=path['drawdown'].max()
    net=round(x.sum(),2)
    total=lambda k:sum(z[k] for z in rows)
    peak=path['capital'].max()
    ref=[z for z in rows if z['key'] in peaks.index]
    counts=defaultdict(int)
    for z in rows: counts[z['day']]+=z['lots']
    return dict(name=name,trades=len(x),wins=sum(x>0),losses=sum(x<0),flat=sum(x==0),win_pct=100*ratio(sum(x>0),len(x)),
        sessions=len(y),active=active,idle=len(y)-active,positive=len(w),negative=len(l),success=100*ratio(len(w),active),
        gross=total('gross'),net=net,charges=total('charges'),slippage=total('slippage'),expectancy=avg(x),avg_active=ratio(net,active),
        avg_session=avg(y),median_day=np.median(y),avg_win_day=avg(w),avg_loss_day=avg(l),best_day=max(y),worst_day=min(y),
        avg_loss=avg(x[x<0]),worst_trade=min(x,default=0),pf=pf(x),daily_pf=pf(y),realized_dd=v.dd(path['realized']).max(),
        mtm_dd=dd,loss_streak=p.streakloss(x),day_streak=p.streakloss(y),recovery=ratio(net,dd),
        capture=100*ratio(net,sum(max(0,z['max_net']) for z in rows)),
        matched_capture=100*ratio(sum(z['net'] for z in ref),sum(peaks.at[z['key'],'peak_net']*z['lots']/2 for z in ref)),
        max_deployed=peak,required=math.ceil(max(0,path['cash_used'].max())*100)/100,per_rupee=ratio(net,peak),
        return_pct=100*ratio(net,peak),avg_minutes=ratio(total('minutes'),len(x)),nov=sum(y[i] for i,d in enumerate(p.days) if d[5:7]=='11'),
        dec=sum(y[i] for i,d in enumerate(p.days) if d[5:7]=='12'),max_positions=max([0]+[1+int(z['simultaneous']) for z in rows]),
        max_concurrent_lots=max([0]+[sum(w['lots'] for w in rows if w['entry']<=z['entry']<w['exit']) for z in rows]),
        max_lots_day=max(counts.values(),default=0),best_share=ratio(max(x,default=0),net),ex_best=net-max(x,default=0),
        giveback=total('giveback'),volume_flags=total('volume_flag'))

def reconcile(rows):
    old=pd.read_csv(base/'portfolio_trade_details.csv').query("strategy=='P6'").set_index('key')
    comparison=[]
    assert len(rows)==len(old)==37
    for z in rows:
        original=old.loc[z['key']]
        record=dict(key=z['key'])
        for field in 'entry exit symbol reason quantity buy raw sell entryfee exitfee net rate'.split():
            a,b=z[field],original[field]
            record[field]=a
            record['old_'+field]=b
            record['ok_'+field]=str(a)==str(b) if field in ('entry','exit','symbol','reason') else abs(a-b)<1e-6
        record['match']=all(val for key,val in record.items() if key.startswith('ok_'))
        comparison.append(record)
    save('baseline_reconciliation',comparison)
    assert all(r['match'] for r in comparison)
    m=metrics('P6',rows)
    for key,value in dict(active=17,positive=11,negative=6,net=164545.52,nov=84953.5,dec=79592.02,
                          mtm_dd=41798.687,worst_trade=-12617.75,worst_day=-19938.78,matched_capture=42.8315).items():
        assert abs(m[key]-value)<.01,(key,m[key],value)
    save('all_trade_forensic_analysis',rows)
    print('Reconciled',m['net'],flush=True)
    return m

def account(name,rows,bm,ref,sacrifices):
    m=metrics(name,rows)
    by={z['key']:z for z in rows}
    missed=early=avoided=converted=false=0
    saved=lost=0
    for z in ref:
        w=by.get(z['key'])
        delta=(w['net'] if w else 0)-z['net']
        if z['net']<0:
            saved+=max(0,delta)
            avoided+=int(w is None or w['net']>=0)
        if z['net']>0:
            missed+=int(w is None)
            lost+=max(0,-delta)
            early+=int(bool(w and w['exit']<z['exit']))
            converted+=int(bool(w and w['net']<0))
            false+=int(bool(w and w['exit']<z['exit'] and w['reason'] in ('fixed','trail','lock','progressive')))
            sacrifices.append(dict(name=name,key=z['key'],baseline=z['net'],new=w['net'] if w else 0,
                reason=w['reason'] if w else 'skipped',delta=delta,earlier=bool(w and w['exit']<z['exit'])))
    a,b=daily(ref),daily(rows)
    m.update(saved_loss_days=(b-a)[a<0].sum(),sacrificed_win_days=(a-b)[a>0].sum(),other_days=(b-a)[a==0].sum(),
        avoided_losses=avoided,loss_savings_gross=saved,early_winners=early,missed_winners=missed,converted=converted,
        false_stops=false,winner_sacrifice_gross=lost,delta=m['net']-bm['net'],dd_reduction=bm['mtm_dd']-m['mtm_dd'],
        capture_delta=m['capture']-bm['capture'],trade_delta=len(rows)-len(ref),avg_loss_reduction=m['avg_loss']-bm['avg_loss'],
        worst_loss_reduction=m['worst_trade']-bm['worst_trade'])
    return m

def setup(data):
    global peaks,alt
    p.setup(data[0])
    for a in p.pool:
        a.candles={v.stamp(b['timestamp']):b for b in data[2][a.idx,str(a.t)]}
        assert a.e==a.t and all(valid(x) for x in a.open)
    peaks=pd.read_csv(f.PREV/'trade_peak_reconstruction.csv').set_index('key')
    alt={}
    # Verify actual expiry availability in both authoritative daily archives.
    audit=[]
    for d,idx in sorted({(a.day,a.idx) for a in p.pool if a.day==a.expiry[:10]}):
        root=v.v.LEGACY_CANDLES if d<'2026-12-21' else v.v.RECENT_CANDLES
        x=pd.read_csv(root/next(b['source_file'] for b in data[0][2] if b['session_date']==d and b['index']==idx),usecols=['index','option_type','expiry'])
        later=x[(x['index']==idx)&x.option_type.isin(['CE','PE'])&(x.expiry>d)]
        audit.append(dict(day=d,index=idx,later_rows=len(later)))
        assert later.empty,'New expiry data needs contract mapping before use'
    save('next_expiry_inventory',audit)
    save('coverage',data[0][2])
    save('missing_data',data[0][3])

def independent():
    groups=configs()
    ref=enrich(run({})[0])
    bm=reconcile(ref)
    results={};runs={};risks=[];sac=[];mapping={}
    def evaluate(name,c):
        rows,events,skip=run(c)
        runs[name]=enrich(rows)
        mapping[name]=c
        risks.extend(dict(name=name,**e) for e in events)
        results[name]=account(name,rows,bm,ref,sac)
    for group,items in groups.items():
        for name,c in items.items(): evaluate(name,c)
    # Select one simple pair from strongest standalone risk and exposure controls.
    # Positive months and at least 70% baseline net required for each leg.
    def choose(keys):
        candidates=[k for k in keys if results[k]['net']>=.7*bm['net'] and min(results[k]['nov'],results[k]['dec'])>0]
        return max(candidates,key=lambda k:results[k]['recovery']) if candidates else 'P6'
    one=choose([*groups['daily_risk_results'],*groups['premium_stop_results'],*groups['breakeven_results'],*groups['trailing_stop_results']])
    two=choose([*groups['expiry_analysis'],*list(groups['correlated_exposure_results'])[1:]])
    combos=groups['combination_leaderboard']
    combos['P6-R']=mapping[one]|mapping[two]
    evaluate('P6-R',combos['P6-R'])
    print('R components',one,two,flush=True)
    for group,items in groups.items():
        if group=='combination_leaderboard':continue
        records=[results[k] for k in ['P6',*items]]
        if group=='expiry_analysis':records.append(dict(name='Expiry_next',status='Unavailable, no later contracts'))
        save(group,records)
    save('daily_breaches',risks)
    save('winning_trade_sacrifice',sac)
    save('all_portfolios',pd.DataFrame(results.values()).sort_values('net',ascending=False))
    save('all_trades',[dict(name=k,**z) for k,rows in runs.items() for z in rows])
    return groups,mapping,results,runs,(one,two)

def simulation(name,rows):
    y=daily(rows)
    rng=np.random.default_rng(62026)
    n=len(y)
    idx=(rng.integers(n,size=(10000,math.ceil(n/3),1))+np.arange(3))%n
    sample=y[idx.reshape(10000,-1)[:,:n]]
    eq=np.c_[np.zeros(10000),sample.cumsum(axis=1)]
    draw=(np.maximum.accumulate(eq,axis=1)-eq).max(axis=1)
    return dict(name=name,trials=len(draw),median=np.median(eq[:,-1]),p05=np.percentile(eq[:,-1],5),
        dd95=np.percentile(draw,95),dd99=np.percentile(draw,99),loss_month=np.mean(eq[:,20]<0),
        adjacent_losses=np.mean(((sample[:,:-1]<0)&(sample[:,1:]<0)).any(axis=1)),
        **{'dd_over_'+str(x):np.mean(draw>x) for x in (20000,30000,50000)}),draw

def stress(short,results,runs):
    sl=[];delays=[];capital=[];mc=[];draws={};targets=[];ticks=[];breaks=[]
    for name,c in short.items():
        print('Stress',name,flush=True)
        y=daily(runs[name])
        m=results[name]
        for t in [1000,2000,3000,5000,7500,10000,15000,20000,-2000,-5000,-7500,-10000,-15000,'2000-3000']:
            count=sum((y>=2000)&(y<=3000) if isinstance(t,str) else y>=t if t>0 else y<t)
            targets.append(dict(name=name,target=t,count=count,active_pct=100*count/m['active'],all_pct=100*count/len(y)))
        a,draws[name]=simulation(name,runs[name])
        mc.append(a)
        ticks.append(metrics(name,enrich(run(c|dict(ticks=True))[0])))
        for r in [0,.001,.0025,.005,.0075,.01]:
            record=metrics(name,enrich(run(c,r=r)[0]))
            sl.append(dict(rate=r,**record))
            if r==.005:m['stress05']=record['net']
        for delay in [0,1,2]:
            delays.append(dict(delay=delay,**metrics(name,enrich(run(c,delay=delay)[0]))))
        for cash in [20000,30000,50000,75000,100000,150000,200000]:
            rows,_,skip=run(c,cash=cash)
            capital.append(dict(cash=cash,rejected=skip['cash'],**metrics(name,enrich(rows))))
        lo=0
        def profit(rate):return round(sum(z['net'] for z in run(c,r=rate)[0]),2)
        for hi in np.arange(.0025,.202,.0025):
            if profit(hi)<=0:break
            lo=hi
        if lo!=hi:
            for _ in range(9):
                mid=(lo+hi)/2
                if profit(mid)>0:lo=mid
                else:hi=mid
            breaks.append(dict(name=name,positive_rate=lo,nonpositive_rate=hi,low_net=profit(lo),high_net=profit(hi)))
        else:breaks.append(dict(name=name,positive_rate=lo))
    for key,data in zip(['slippage_sensitivity','execution_delay_results','capital_requirement_analysis','monte_carlo_results',
                     'daily_target_probability','tick_sensitivity','break_even_slippage'],[sl,delays,capital,mc,targets,ticks,breaks]):save(key,data)
    return draws

def shortlist(groups,mapping,results):
    return {k:mapping[k] for k in [*groups['combination_leaderboard'],'D50_3','D45_3','BE15_10','Expiry_SENSEX','Exposure_F']}

def breakdown(runs):
    daily_rows=[];parts=[];loss=[]
    for name,rows in runs.items():
        y=daily(rows)
        groups=defaultdict(list)
        for z in rows:
            hour=z['entry'].hour
            labels=[z['day'][:7],z['index'],z['side'],'expiry' if not z['dte'] else 'non-expiry',
                str(z['dte'])+' DTE' if z['dte']<3 else '3+ DTE',
                'overlap' if z['simultaneous'] else 'solo','before 10' if hour<10 else '10-12' if hour<12 else '12-14' if hour<14 else '14+']
            for label in labels:groups[label].append(z)
        for label,sub in groups.items():
            parts.append(dict(bucket=label,**metrics(name,sub)))
        for day,value in zip(p.days,y):
            trades=[z for z in rows if z['day']==day]
            record=dict(name=name,day=day,net=value,trades=len(trades),lots=sum(z['lots'] for z in trades),
                activated=sum(bool(z['d_activation']) for z in trades),both=any(z['simultaneous'] for z in trades),
                gross=sum(z['gross'] for z in trades),charges=sum(z['charges'] for z in trades),
                positive_excursions=sum(z['max_net']>0 for z in trades),reasons=' '.join(z['reason'] for z in trades))
            daily_rows.append(record)
            if name=='P6' and value<0:loss.append(record)
    save('losing_day_analysis',loss)
    save('daily_pnl_comparison',daily_rows)
    save('breakdowns',parts)
    save('monthly_comparison',[x for x in parts if x['bucket'].startswith('2026')])
    return loss

def tests(runs,results):
    checks=[]
    def check(test,ok):
        checks.append(dict(test=test,passed=bool(ok)))
    check('activation at 40 and declining close',f.confirms(100,[140]+[130]*5,[136,135,134,133,132,131]))
    check('equal peak resets',not f.confirms(100,[140,140]+[130]*4,[136,135,134,133,132,131]))
    check('below gate',not f.confirms(100,[139]+[130]*5,[136,135,134,133,132,131]))
    z=dict(buy=100,tick=.05,be=101)
    check('breakeven gate',level(z,114,dict(arm=15))[0]==0 and level(z,115,dict(arm=15))[0]==100)
    check('cost lock',level(z,115,dict(arm=15,lock='cost'))[0]==101)
    check('progressive monotone',np.all(np.diff([level(z,h,dict(prog=True))[0] for h in range(100,210)])>=0))
    check('trailing high',level(z,150,dict(arm=20,trail=10))[0]==135)
    a=copy.deepcopy(p.pool[0])
    a.open[:5]=[100,100,74,72,70]
    a.low[:5]=[99,98,73,71,69]
    a.high[:5]=[101,102,75,73,71]
    a.close[:5]=a.open[:5]
    b=plan(a,2,dict(fixed=15),0,0)
    check('fixed and gap fill',b['raw']==74 and b['j']==2 and b['reason']=='fixed')
    a.high[0]=130
    a.low[0]=95
    a.open[1]=120
    a.low[1]=110
    a.high[1]=121
    b=plan(a,2,dict(arm=15,trail=10),0,0)
    check('no same-bar high-low stop',b['j']==2 and b['reason']=='trail')
    a.high[4:]=500
    check('future prices ignored',plan(a,2,dict(arm=15,trail=10),0,0)['j']==2)
    a.open[0]=np.nan
    check('missing opening bar',plan(a,2,{},0,0) is None)
    check('simultaneous',results['P6']['max_positions']==2)
    check('single open',results['P6-G']['max_positions']==1)
    check('one trade and deterministic tie',results['P6-O']['max_lots_day']==2 and runs['P6-O'][0]['index']=='NIFTY')
    check('expiry filter',all(z['dte']>0 for z in runs['P6-H']))
    check('cash',not run({},cash=0)[0])
    check('charges',all(abs(z['gross']-z['charges']-z['net'])<.006 and z['charges']>0 for z in runs['P6']))
    check('adverse slippage',all(z['sell']<z['raw'] and z['buy']>z['entry_raw'] for z in runs['P6']))
    rows,events,_=run(dict(limit=10000))
    check('daily overshoot and halt',len(events)>0 and any(e['overshoot']>0 for e in events) and
          all(z['entry']<e['time'] for e in events for z in rows if z['day']==e['day']))
    check('baseline',pd.read_csv(out/'baseline_reconciliation.csv').match.all() and results['P6']['trades']==37)
    check('every allocation balances',all(abs(m['net']-results['P6']['net']-m['saved_loss_days']+m['sacrificed_win_days']-m['other_days'])<.01 for m in results.values()))
    check('tick rounding',up(100.011,.05)==100.05)
    save('automated_tests',checks)
    assert all(x['passed'] for x in checks),[x for x in checks if not x['passed']]

def plots(runs,results,draws):
    directory=out/'charts'
    directory.mkdir(exist_ok=True)
    names=['P6','P6-R','P6-O','P6-P']
    colors=['#13568a','#04846e','#c15913','#814db9']
    def start(title,caption):
        title=title.replace("&","&amp;")
        return ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="530" viewBox="0 0 960 530" font-family="Segoe UI, sans-serif" fill="#183249"><rect width="100%" height="100%" fill="#f7fafc"/>',
                f'<text x="35" y="39" font-size="23" font-weight="650">{title}</text><text x="35" y="65" font-size="15">{caption}</text>']
    def finish(file,s):
        (directory/(file+'.svg')).write_text(''.join(s)+'</svg>',encoding='utf8')
    def plot(file,title,caption,series,labels=None,kind='line'):
        s=start(title,caption)
        xy=[(np.array(x),np.array(y)) for x,y in series.values()]
        low=min(0,min(y.min() for x,y in xy))
        high=max(0,max(y.max() for x,y in xy))
        left=min(x.min() for x,y in xy)
        right=max(x.max() for x,y in xy)
        X=lambda x:118+770*(x-left)/(right-left)
        Y=lambda y:453-328*(y-low)/(high-low)
        for v0 in np.linspace(low,high,6):
            s.append(f'<path d="M90 {Y(v0)}H920" stroke="#d7e3eb"/><text x="83" y="{Y(v0)+5}" text-anchor="end" font-size="13">{v0:,.0f}</text>')
        s.append(f'<path d="M90 {Y(0)}H920" stroke="#7890a2"/>')
        for i,(x,y) in enumerate(xy):
            col=colors[i%4]
            s.append(f'<text x="{105+i*200}" y="99" fill="{col}" font-weight="bold">{list(series)[i]}</text>')
            if kind=='line':
                pts=' '.join(f'{X(a):.2f},{Y(b):.2f}' for a,b in zip(x,y))
                s.append(f'<polyline points="{pts}" stroke="{col}" fill="none" stroke-width="2.2"/>')
            elif kind=='bar':
                width=min(40,650/len(x)/len(series))
                for a,b in zip(x,y):
                    s.append(f'<rect x="{X(a)+(i-len(series)/2)*width}" y="{min(Y(b),Y(0))}" width="{width}" height="{abs(Y(b)-Y(0))}" fill="{col}"><title>{b:,.2f}</title></rect>')
            else:
                for a,b in zip(x,y):
                    s.append(f'<circle cx="{X(a)}" cy="{Y(b)}" r="4" opacity=".72" fill="{col}"><title>{a:,.1f}, {b:,.1f}</title></circle>')
        for a,label in (labels if labels is not None else [(a,f'{a:,.1f}') for a in np.linspace(left,right,6)]):
            s.append(f'<text x="{X(a)}" y="482" text-anchor="middle" font-size="13">{label}</text>')
        s.append('<text x="35" y="516" font-size="12">KINGMAKER   /   PHASE 6     •     DEVELOPMENT REPLAY     /     NOV–DEC 2026</text>')
        finish(file,s)
    def seq(y):return np.arange(len(y)),y
    labels=[(i,d[5:]) for i,d in enumerate(p.days) if i%3==0]
    paths={n:p.path(runs[n]) for n in names}
    for key,title in [('equity','Portfolio equity • cumulative MTM'),('drawdown','Drawdown from previous MTM peak')]:
        plot(key,title,'INR by observed session • one-minute open marks',{n:seq(paths[n][key]) for n in names},[(i*375,d) for i,d in labels])
    plot('daily','Daily net P&L','INR by observed session',{n:seq(daily(runs[n])) for n in names[:2]},labels,'bar')
    plot('monthly','Monthly net P&L','INR • incomplete calendar coverage',{n:([0,1],[results[n]['nov'],results[n]['dec']]) for n in names},[(0,'Nov'),(1,'Dec')],'bar')
    plot('stops','Fixed stop sensitivity','Net INR by premium stop (%)',{'Fixed stop':([5,7.5,10,12.5,15,17.5,20,25],[results['S'+str(x)]['net'] for x in [5,7.5,10,12.5,15,17.5,20,25]]),'P6':([5,25],[results['P6']['net']]*2)})
    plot('mfe_mae','Excursions before exit','Favourable (%) vertically vs adverse magnitude (%) horizontally',
        {k:([-z['mae_pct'] for z in runs['P6'] if (z['net']>0)==w],[z['mfe_pct'] for z in runs['P6'] if (z['net']>0)==w]) for k,w in [('Win',True),('Loss',False)]},kind='scatter')
    for file,x,title,caption in [('slippage_sensitivity','rate','Slippage sensitivity','Net INR by adverse slippage per side (%)'),
                                ('capital_requirement_analysis','cash','Funding constraints','Net INR by starting cash (INR)')]:
        df=pd.read_csv(out/(file+'.csv'))
        plot(file,title,caption,{n:(df[df.name==n][x]*(100 if x=='rate' else 1),df[df.name==n].net) for n in names})
    for k,bags,title in [('giveback',{n:[z['giveback'] for z in runs[n]] for n in names[:2]},'Profit giveback per trade'),
                           ('monte_carlo',{n:draws[n] for n in names[:2]},'Bootstrap drawdown • daily closes')]:
        edges=np.linspace(0,max(map(max,bags.values())),21)
        plot(k,title,'Count per bin • INR at bin centre',{n:((edges[1:]+edges[:-1])/2,np.histogram(x,edges)[0]) for n,x in bags.items()},kind='bar')
    plot('risk_return','Risk and return','Net INR vertically vs MTM drawdown (INR) horizontally',
        {k:([x['mtm_dd'] for n,x in results.items() if (n.startswith('P6'))==w],[x['net'] for n,x in results.items() if (n.startswith('P6'))==w]) for k,w in [('Standalone',False),('Combinations',True)]},kind='scatter')
    s=start('Rule D • net P&L in thousands of INR','Rows show activation gain. Columns show stagnation minutes. Darker cells earned more.')
    for i,t in enumerate(range(10,51,5)):
        s.append(f'<text x="80" y="{138+i*41}">{t}%</text>')
        for j,n in enumerate([2,3,5,7,10]):
            x=150+j*150
            if i==0:s.append(f'<text x="{x+55}" y="96">{n} min</text>')
            val=results[f'D{t}_{n}']['net']/1000
            s.append(f'<rect x="{x}" y="{114+i*41}" width="146" height="38" fill="#006c65" opacity="{.1+.9*(val-85)/95}"/><text x="{x+49}" y="{139+i*41}" fill="{"white" if val>138 else "#142b42"}">{val:.1f}</text>')
    finish('rule_d_heatmap',s)

def table(frame,columns):
    cols=columns.split()
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f'{x:,.2f}'
        return str(x)
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]+['| '+' | '.join(map(fmt,row))+' |' for row in frame[cols].itertuples(index=False,name=None)])

def finish(study,draws,original):
    groups,mapping,results,runs,legs=study
    short=shortlist(groups,mapping,results)
    allresults=pd.DataFrame(results.values()).sort_values('net',ascending=False,kind='stable')
    board=allresults[allresults.name.isin(groups['combination_leaderboard'])].copy()
    board.insert(0,'rank',range(1,len(board)+1))
    save('combination_leaderboard',board)
    save('one_trade_per_day_results',board[board.name.isin(['P6-O','P6-P'])])
    save('one_trade_daily',pd.read_csv(out/'daily_pnl_comparison.csv').query("name in ['P6-O','P6-P']"))
    save('portfolio_rankings',allresults.assign(net_rank=allresults.net.rank(ascending=False,method='min'),
        dd_rank=allresults.mtm_dd.rank(method='min'),recovery_rank=allresults.recovery.rank(ascending=False,method='min')))
    save('risk_targets',[dict(name=n,profit=m['net']>=.95*results['P6']['net'],success=m['success']>=70,
        mtm=m['mtm_dd']<25000,loss=m['worst_day']>-10000,months=min(m['nov'],m['dec'])>0,
        stress=m['stress05']>0,recovery=m['recovery']>results['P6']['recovery'],concentration=m['best_share']<results['P6']['best_share'])
        for n,m in results.items() if n in short])
    # Companion grid keeps the momentum test fixed at five minutes.
    second=[]
    for n,c in groups['rule_d_threshold_results'].items():
        rows=enrich(run(c|dict(fixed_confirm=True))[0])
        second.append(dict(**c,**metrics(n,rows)))
    save('rule_d_fixed_five_minute_confirmation',second)
    save('tick_rounding_all',[metrics(n,enrich(run(c|dict(ticks=True))[0])) for n,c in mapping.items()])
    # Compare the actual daily changes, including reversal of profitable days.
    ref=daily(runs['P6'])
    save('daily_changes',[dict(name=n,day=d,baseline=a,new=b,change=b-a) for n,rows in runs.items()
        for d,a,b in zip(p.days,ref,daily(rows))])
    plots(runs,results,draws)
    import xml.etree.ElementTree as ET
    charts_list=list((out/'charts').glob('*.svg'))
    assert len(charts_list)==12
    for file in charts_list: ET.parse(file)
    manifest=json.loads((base/'frozen_validation_manifest.json').read_text())
    sources=manifest['dependencies']|{f.SOURCE.name:manifest['source']}
    matches=[dict(file=file,frozen=digest,match=p.digest(f.ROOT/file)==digest) for file,digest in sources.items()]
    save('frozen_source_checks',matches)
    assert all(z['match'] for z in matches)
    charts='\n\n'.join('!['+x.stem+'](charts/'+x.name+')' for x in sorted((out/'charts').glob('*.svg')))
    config=dict(source=str(base),period=p.days,capital=300000,timezone='Asia/Kolkata',slippage=.0025,delay=0,
        adverse_rates=[0,.001,.0025,.005,.0075,.01],delays=[0,1,2],funding=[20000,30000,50000,75000,100000,150000,200000],
        seed=62026,block=3,draws=10000,groups=groups,shortlist=short,legs=legs,hashes=original,
        entry=v.parent,signals=len(p.pool),fixed_confirmation_grid=True,tick_stress=True)
    (out/'research_configuration.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    forward=['P6','P6-R','D50_3','P6-O']
    (out/'paper_freeze.json').write_text(json.dumps(dict(after='2026-12-26',candidates={n:mapping[n] for n in forward},
        cash=300000,minimum_full_months=6,minimum_trades_each=100,maximum_mtm=25000,pf_above=1.5,expectancy_above=0,
        stress_rate=.005,stress_net_above=0,unresolved=0),indent=2),encoding='utf8')
    (out/'out_of_sample_readiness.md').write_text("""# Paper-forward protocol

No independent result. All 26 observations were examined previously. October proxy contracts and index-only files are ineligible. No untouched complete contract archive was identified. Do not use calendar gaps as test sessions.

Freeze paper_freeze.json, research_configuration.json and source checksums before the first new session. Keep P6 as paired control, P6-R as the principal risk hypothesis, D50_3 as the secondary threshold hypothesis and P6-O as the two-lot mandate comparison. Use separate 300,000 INR simulated accounts and identical unseen sessions. No broker orders. This document is a protocol, not a running monitor.

1. Start before 09:15 IST. Record contract master, lot and tick, previous complete spot pivots and indicator warmup. Preserve time-stamped depth, spot, chain, data gaps and clock drift.
2. Log every eligible signal and rejection, order decision, first executable quote, partial quantity, charges, depth, fill time, position, minute MTM and reconciliation. Buy at available asks and sell into bids. Maintain a paired adverse 0.50% per-side shadow account and observe one-minute delay sensitivity. Never fill missing quotes. Flag outages across all arms and retain every affected date.
3. Reconcile cash, quantity and end-of-day flat inventory daily. Halt a paper arm at 25,000 INR MTM drawdown and record a failed risk gate. Review at 25, 50, 75 and 100 trades without changing parameters. No early success declaration.
4. After at least six complete unseen months AND 100 closed trades per arm, require positive after-cost expectancy, profit factor above 1.5, positive stressed net, MTM drawdown below 25,000 INR and zero unresolved execution or data issues. Report paired daily differences with block intervals, missed trades and largest-day dependence. Require improvements to persist across months and execution assumptions. Any retuning restarts the unseen window. Passing does not authorize live orders.
""",encoding='utf8')
    read=lambda name:pd.read_csv(out/(name+'.csv'))
    focus=['P6','P6-R','P6-O','P6-P','BE15_10','D50_3','Expiry_SENSEX']
    subset=lambda df:df[df.name.isin(focus)]
    delays=subset(read('execution_delay_results'))
    threshold=read('rule_d_threshold_results').iloc[1:].copy()
    threshold['threshold']=threshold.name.str.extract(r'D(\d+)')[0].astype(int)
    threshold['minutes']=threshold.name.str.split('_').str[-1].astype(int)
    grid=threshold.pivot(index='threshold',columns='minutes',values='net').rename(columns=str).reset_index()
    report=f"""# KINGMAKER Phase 6 | Profit protection and portfolio risk

**Development study only • 26 observed sessions • 17 active baseline days • 172 candidate signals • INR after costs**

Retain P6 as the control. No change met every target. The apparent P6-R edge was 4,667.64 and disappeared at 0.50% slippage or an extra minute of latency. Its 15,513.30 worst day also exceeded the 10,000 target. Do not deploy these results live.

## Decision summary

* Highest net across 164 labelled configurations, including equivalent controls, was D50_3 at 177,994.05. Drawdown stayed at 41,798.69. SENSEX alone had the smallest MTM drawdown at 19,974.51 and earned 96,216.69. P6-R led recovery at 6.86, measured as net divided by MTM drawdown. Within the 19 named combinations P6-P had the smallest drawdown.
* P6-R uses the original 40% Rule D, arms a 10% premium lock after a 15% gain and skips SENSEX 0 DTE. Its two components were selected separately by recovery among controls retaining 70% of P6 and positive net in both months. The risk pool contained stops, locks, trails and daily limits. The allocation pool contained expiry and exposure variants. Components were {legs[0]} and {legs[1]}. This selection reuses the sample and has no independent statistical support.
* The best one-trade, two-lot daily result was P6-O. Its 11 wins in 17 trades averaged 4,153.16 per active day and 2,715.53 over all 26 observations. The worst day lost 12,617.75. P6-P saved 6,561.92 of drawdown at a cost of 2,719.98 net. P6-O's largest winner contributed 33% of net. Its historical minimum opening cash was 52,327.64 for the same trades, while peak concurrent debit was 35,774.82. Lower funding changes the trade set. These are historical cash paths without a safety buffer.
* Reducing Rule D to 20% raised daily success to 70.59% and lowered drawdown but cost 8,323.79, narrowly missing 95% preservation. Entry-price breakeven at 15% cost 33,039.70. The cost-adjusted version netted 134,366.09. The 10% lock after 15% earned 176,139.75 but fell to 115,966.60 after a one-minute delay. This distinction matters when interpreting the apparent benefit of locks.
* One open position cut drawdown but lost 76,636.55 of net. Restricting both indices to one trade each preserved 153,802.92. Excluding all expiry trades removed 16,973.45 net. The five expiry trades had opposite contributions across indices. Excluding just three SENSEX expiry trades gained 13,304.40. Evidence is too thin for a blanket exclusion.
* The 10,000 daily loss rule halted six sessions including recoveries. Actual worst loss was 11,099.85. Frozen entry comparisons alone cannot capture changes to later signals.

## Named combinations ranked by net

Saved is change on P6 losing days. Sacrificed is baseline minus candidate on P6 profitable days. These signed totals include replacement trades. Per-date changes are in daily_changes.csv. Rates are percentages. Average session includes zero days.

{table(board,'rank name trades win_pct success net avg_session mtm_dd worst_day recovery saved_loss_days sacrificed_win_days')}

A/B/C use 20/25/30% activation. D is entry-price breakeven at 15%, E a 15% fixed stop, F a 10,000 daily loss halt, G one open, H skips 0 DTE. I/J/K/L add D/E/F/G respectively to B. M combines B+D+F, N combines B+D+G. O and P take only the first signal with 40% and 25% activation. Q combines B+D+E+F. R is defined above. Full definitions and duplicates are preserved in research_configuration.json.

## Trade audit

All 37 fills matched the Phase 5 reference at both ends, including quantity, rate, fees and trade net. November 84,953.50 and December 79,592.02 sum to 164,545.52. There were 23 winners, 14 losers and no flat trades. Ten Rule D exits, 15 SuperTrend exits and 12 square-offs. The six negative days lost 56,021.31 together. The last two account for 63.28%. All 11 positions on these days had a positive estimated peak after fees, zero Rule D activations and SuperTrend exits. Five days had overlapping index positions. The December 14 positions peaked below 3% premium appreciation. This was a near-immediate failure. On December 17 the contracts first rose 15.7% and 20.6%. Their gains later reversed.

{table(read('losing_day_analysis'),'day trades activated both gross charges net')}

Ten of 23 winners never activated Rule D either. They earned 57,183.43 and surrendered about 42,447 from their individual best marks. A high-water mark is a hindsight diagnostic and is not an executable portfolio profit. Raw OHLC extremes use the holding interval from entry through the last bar before exit plus exit open. Estimated extreme net uses the sale haircut and fees. Negative MAE indicates adverse movement. Giveback is peak net minus realized net, divided by positive peak net for the percentage. Overlap counts minutes shared with another position.

Phase 5 matched capture for P6 was 42.83% using the older fixed reference peaks. The separate holding-period capture is 42.73%, net divided by summed positive peaks on trades actually held. Matched capture scales reference peaks proportionally for half sizes. Differences in trade set and holding time can move these ratios in opposite directions. P6-R captured 48.10% on its own paths but only 35.61% on matched peaks.

## Two-lot daily targets

P6-O crossed 2,000 on ten sessions and 3,000 on eight. Exactly two observations fell inside the band, December 2 and 24. P6-P exceeded both thresholds more often but had lower total earnings. The active-day mean is sensitive to occasional large winners. Neither series supports a daily income expectation.

Positive targets mean at least the stated profit. Negative thresholds use strictly larger losses. The interval is inclusive.

{table(read('daily_target_probability').query("name in ['P6-O','P6-P'] and target in ['2000','3000','2000-3000']"),'name target count active_pct all_pct')}

## Rule D grid

{table(grid,'threshold 2 3 5 7 10')}

At 45–50% and 3–10 minutes each cell exceeded P6 net, though the best sits at the upper boundary. At 15–20% and 3–7 minutes the results clustered around 151–161 thousand and gave up profit. This is local development stability only. With a fixed five-minute momentum lag, 50% at either two or three stagnant minutes earned 173,095.20. Phase 5 couples the comparison lag to the stagnation window. rule_d_fixed_five_minute_confirmation.csv separately holds the comparison lag at five.

## Allocation and expiry

{table(read('correlated_exposure_results'),'name trades net max_deployed required max_positions max_concurrent_lots max_lots_day per_rupee success avg_active worst_day mtm_dd')}

A allows both, B one open, C first filled signal only, D once per index, E NIFTY, F SENSEX, G two concurrent lots, H one lot each on simultaneous signals, I blocks same direction and J selects higher directional RSI distance from 50 on a tie. NIFTY precedes SENSEX on equal scores and all other simultaneous signals. H keeps two lots on an isolated signal and never retroactively resizes. G and B coincide. A two-lot concurrent cap permits multiple trades in one day.

{table(read('expiry_analysis'),'name trades net worst_day mtm_dd')}

The five relevant index/date archives contained no next expiry. No substitute fills. DTE is calendar days. breakdowns.csv attributes whole trades by index, month, side, expiry, DTE, entry hour and any overlap. Subsets retain the full 26-session denominator and are attribution views, not separate filtered strategy replays.

## Stress and uncertainty

{table(subset(allresults),'name nov dec stress05 best_share ex_best pf required')}

{table(delays,'name delay net mtm_dd')}

{table(subset(read('monte_carlo_results')),'name median p05 dd95 dd99 loss_month adjacent_losses dd_over_20000 dd_over_30000 dd_over_50000')}

Simulation uses 10,000 paired circular moving-block draws of length three, 26 session INR returns per path, constant size and seed 62026. Equivalent to resampling noncompounded returns on 300,000. Monthly loss means negative after the first 20 sampled sessions. Adjacent losses means at least one pair in 26. Probabilities are fractions. Drawdowns use daily closes, so intraday losses can be larger. Zero sessions and both indices stay together. Only 17 baseline active dates, incomplete calendar coverage, selection across many variants, overlapping blocks and two partial months make tail and loss probabilities highly uncertain. Resampling cannot create unseen regimes. Capital scenarios separately rerun chronological affordability, rejecting unfunded orders.

## Execution and audit conventions

* Phase 5 inputs from November 5 to December 24, IST. Only observations in coverage.csv count. December 9 has 113 minutes per index and 524 missing underlying minutes combined. It had no trades. Calendar gaps were not counted as zero returns. No selected option window lacked a minute through 15:20. No forward filling. Lot mappings and tick fallback come from the inherited instrument master. Two lots equal 130 NIFTY or 40 SENSEX units on these paths. Independent contract-by-contract historical master verification is pending.
* Completed five-minute spot candles, 09:20 inclusive to 14:45 exclusive. CE requires bullish SuperTrend (Wilder ATR 10, multiplier 3), close above its line, traditional prior-session R1 and the upper 20-period two-standard-deviation band, RSI(14) above 55. PE reverses comparisons with S1, lower band and RSI below 45. Nearest expiry then closest premium to 1% of spot from the prior completed minute, followed by strike proximity and symbol. One position per index, no same-index entry at its exit boundary. Capital debited on fill and released on sale. Earlier exits permit later signals. No extra cooldown.
* Rule D uses running option highs at or above 1.4 times slipped buy, five completed lower highs since the last equal or higher peak and a strictly lower close versus five minutes earlier, checked on aligned spot closes. SuperTrend flip and 15:20 use the earlier valid boundary. Independent causal exit schedules are merged chronologically with portfolio halts. Stop levels use completed prior highs only and never loosen. A gap through an armed stop uses the opening print. An intraminute touch is detected after completion and sold at the following open, which may recover or gap further. Entry-bar lows may trigger fixed stops for the next open. No intrabar high-to-low sequencing. Cost breakeven solves both fees and exit slippage. Daily checks use realized plus previous completed close liquidation after costs, including adverse sell slippage. A breach blocks all subsequent entries. No clipping.
* One-minute candle approximation without bid/ask depth. Stops round upward to the inherited 0.05 tick. Phase 5 slippage is an economic price adjustment rounded to four decimals. Preserving it is necessary for reconciliation. tick_rounding_all.csv separately replays adverse whole-tick buys and sells. Gross includes slippage before charges, with slippage shown separately. Charges use the inherited phase2 order calculator. MTM reproduces Phase 5 open marks less paid costs. Recovery equals net divided by MTM drawdown. Required cash is the maximum pre-funded deficit including earlier losses. Loss streaks use exit order and observed sessions, with zero sessions resetting daily runs.
* Both legs receive the quoted adverse rate. Delays move entry and exit by one or two additional minutes, including square-off where actual later prints exist. Break-even brackets use the first sampled nonpositive point on a 25 bp grid refined by nine bisections. Re-entry can make the curve discontinuous. Rates are decimals. Sensitivities are independent scenarios. All 19 combinations plus five standalone contrasts were stressed.
* 32 of 37 P6 tick mappings used exact symbols and five used the family fallback. The complete ranked file is portfolio_rankings.csv. The eight group CSVs, all_trades.csv, winning_trade_sacrifice.csv, daily_breaches.csv, automated_tests.csv and paper_freeze.json provide the audit trail. No production or broker changes.

## Charts

{charts}
"""
    (out/'KINGMAKER_PHASE6_FINAL_REPORT.md').write_text(report,encoding='utf8')
    after=hashes()
    save('source_integrity',[dict(file=x,before=y,after=after[x],unchanged=y==after[x]) for x,y in original.items()])
    assert all(after[x]==y for x,y in original.items())
    print('Completed',out,flush=True)

def main():
    out.mkdir()
    print(out,flush=True)
    h=hashes()
    setup(f.k.prepare())
    study=independent()
    groups,mapping,results,runs,legs=study
    tests(runs,results)
    breakdown(runs)
    draws=stress(shortlist(groups,mapping,results),results,runs)
    finish(study,draws,h)

if __name__=='__main__':
    main()
