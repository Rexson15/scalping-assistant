"""Offline KINGMAKER 6.6. No market connection. Execute with project python -B."""
from pathlib import Path
import datetime as dt, json, hashlib, itertools, math, sys, io, unittest
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
import pandas as pd
import kingmaker_phase6_5_execution_research as h
from backtest_kingmaker import traditional_pivots
g,p,f,v,M=h.g,h.p,h.f,h.v,h.M
prior=p.DATA/'kingmaker_phase6_5_20261226_210804_539473'
out=p.DATA/f.localnow().strftime('kingmaker_phase6_6_%Y%m%d_%H%M%S_%f')
old=json.loads((prior/'selection.json').read_text())['configurations']
bench=['H2','P6','P6-R','D50_3','T10','F0111','T8']
B=old['H2']
grid=[(.0025,0,0),(.005,0,0),(.0025,1,1),(.0025,2,2),(.005,1,1),(.01,0,0)]
labels=['normal','half','lag1','lag2','both','onepct']
capitals=[20000,30000,50000,75000,100000,125000,150000,200000]
progress={'A':[(20,'cost'),(30,10),(40,15)],'B':[(20,5),(30,10),(40,20)],'C':[(25,5),(40,15),(60,30),(100,50)]}
def save(name,x):pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def read(name):return pd.read_csv(out/(name+'.csv'))
def signature(c):return json.dumps(c,sort_keys=True)
def digest(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def groups():
    exposure=[{},dict(single=True),dict(policy='same'),dict(policy='reduce'),dict(lots=1),dict(once=True),dict(cap=1),dict(cap=2),
        dict(index='NIFTY'),dict(index='SENSEX'),dict(policy='losing'),dict(policy='armed'),dict(tie='strength')]
    repeat=[{},dict(re='loss'),dict(re='max2'),*[dict(cool=t) for t in [5,10,15]],dict(re='fresh'),dict(re='swing'),dict(re='failure'),dict(re='streak')]
    gr=dict(benchmarks={n:old[n] for n in bench},
        breakout_failure_results={f'E{j}_{n}':dict(early=j,confirm=n) for j in range(1,7) for n in ([2] if j==5 else [1,2])},
        early_momentum_results={f'M{t}_{k}':dict(check=t,condition=k) for t in [5,10,15,20,30] for k in ['below','down5','down10','pivot','weak']},
        profit_protection_results={**{f'L{i}':dict(arm=t,lock=k) for i,(t,k) in enumerate([(15,0),(20,5),(20,10),(25,5),(25,10),(30,10),(30,15),(35,15),(40,20)],1)},**{'Prog'+k:dict(prog=k) for k in progress}},
        atr_stop_results={**{f'Fixed{x}':dict(fixed=x) for x in [10,15,20,25,30]},
          **{f'Opt{n}x{k}':dict(atr=n,mult=k) for n in [7,14] for k in [1.5,2,2.5]},
          **{f'Spot14x{k}':dict(spot=k) for k in [1,1.5,2]},'Swing':dict(swing=True),'Signal':dict(early=3,confirm=1),'Pivot':dict(early=2,confirm=1)},
        correlated_exposure_results={**{f'C{i}':c for i,c in enumerate(exposure,1)},'TieN':dict(tie='NIFTY'),'TieS':dict(tie='SENSEX')},
        reentry_analysis={f'R{i}':c for i,c in enumerate(repeat,1)},
        portfolio_risk_results={**{'Loss'+str(k):dict(limit=k) for k in [5000,7500,10000,12500,15000]},
         **{f'Peak{t}_{k}':dict(peak=t,give=k) for t in [10000,15000,20000,30000] for k in [25,40,50]}})
    flat={n:c for group in gr.values() for n,c in group.items()}
    combos=[{},flat['Pivot'],flat['Signal'],flat['L3'],flat['ProgB'],flat['Fixed20'],flat['Loss10000'],flat['C3'],flat['C4'],flat['C6'],flat['R7'],
        flat['L3']|flat['Loss10000'],flat['Signal']|flat['C4'],flat['ProgB']|flat['R2'],flat['Spot14x1.5']|flat['C4'],flat['C7'],flat['C5']]
    gr['improved_h2_leaderboard']={'H2-'+k:c for k,c in zip('0ABCDEFGHIJKLMNOP',combos)}
    return {k:{n:(c if k=='benchmarks' else B|c) for n,c in d.items()} for k,d in gr.items()}

def register():
    out.mkdir()
    print(out,flush=True)
    documents=[]
    for folder in [g.base,h.prior,prior]:
        for x in sorted(folder.iterdir()):
            if x.suffix not in ('.json','.md'):continue
            txt=x.read_text(encoding='utf-8-sig')
            summary=', '.join(json.loads(txt).keys()) if x.suffix=='.json' else ' | '.join(s for s in txt.splitlines() if s.startswith('#'))
            documents.append(dict(file=str(x),sha256=digest(x),contents=summary))
    save('previous_research_inventory',documents)
    cfg=dict(registered=str(f.localnow()),definitions=groups(),steps=progress,screen=grid,cash=capitals,
        early='5m closes. E3 high/low breach. E5 two adverse bodies. E6 failed pivot or band plus adverse RSI vs entry. Consecutive states. Only bars starting at or after fill.',
        checkpoint='Option close at elapsed checkpoint. Last completed spot pivot or weak RSI vs entry and no positive high.',
        atr='Option SMA true range from n contiguous prior minutes frozen at signal, otherwise entry blocked. Spot ATR14 EWM from original research. Fixed at signal close. Swings 2 bars left/right confirmed by signal.',
        tie='NIFTY first, C13 selects one by signed pivot distance / spot ATR then NIFTY. C4 same direction only. C5 one lot per index. C11 and C12 deny second if no live prior mark or activation. C12 uses D activation.',
        re='Per session per index. Fresh requires prior 5m candle not beyond both band and pivot. R8 crosses last confirmed swing after previous exit. R9 last loss with pivot or signal invalidation. R10 shuts entries after two consecutive realized portfolio losses.',
        classification='Primary order A first five-minute net negative and MFE below 5% over life, B peak >=5%, D repeat, G 0 DTE, E prior ATR expansion >1.2 and pivot recross, F MFE <5% over >=30min, H no-slippage replay winner at same signal, C overlap, I other. Not causal.',
        Q='Highest minimum net/maximum DD over screen from exit and allocation/reentry groups separately. Each must retain >=75% net and positive months, change trades or P&L, exclude outright index filters. Pair only, no grid.',
        selection='Among changed H2 rules retaining 90% normal with both months positive and min 80% at half+1, maximize six-case minimum net divided by worst MTM. Break ties fewer fields then name. Also compare named A-Q. No threshold fitting.',
        shortlist='All named portfolios and controls plus independent floor/DD leader, highest combined net, best recovery and lowest drawdown.',
        risk_budget='Illustrations only. Maximum 10% observed drawdown and 5% worst day relative to starting capital, also show stressed requirement.',
        seed=660026,blocks=[1,3,5],paths=10000,hashes={k:w for k,w in g.hashes().items() if 'phase6_6' not in k})
    path=out/'research_configuration.json'
    path.write_text(json.dumps(cfg,indent=2),encoding='utf8')
    (out/'plan.sha256').write_text(digest(path))

def prepare(data):
    h.out=out;h.prepare(data)
    for (group,idx),raw in data[1].items():
        by=defaultdict(list)
        for r in raw:by[str(r['timestamp'])[:10]].append(r)
        complete={r['session_date'] for r in data[0][2] if r['session_complete']=='yes'}
        for s,x in v.features(raw,5):
            for a in p.pool:
                if a.idx!=idx or a.sign!=s or a.day not in by:continue
                prior_day=max(d for d in by if d<a.day and d in complete)
                prev=by[prior_day]
                a.pivot=traditional_pivots(prev)[1 if s==1 else 2]
                t=a.t;row=x.loc[t]
                assert s*(row.close-a.pivot)>0
                a.strength=s*(row.close-a.pivot)/row.atr
                a.signal_edge=row.low if s==1 else row.high
                a.at=x.loc[:t].iloc[-2]
                a.fresh= s*(a.at.close-a.pivot)<=0 or s*(a.at.close-(a.at.bollinger_upper if s==1 else a.at.bollinger_lower))<=0
                series=x.loc[:t]
                a.sw=row.level
                other=series.high*s if s==1 else -series.low
                confirmed=other.shift(2).where(other.shift(2)==other.rolling(5).max()).dropna()
                a.cross=bool(len(confirmed) and s*a.at.close<=confirmed.iloc[-1]<s*row.close)
                a.swing_time=confirmed.index[-1] if len(confirmed) else None
                a.bars5=x.loc[t+M:a.times[-1]]
                a.loc5=np.array([int((b-t)/M) for b in a.bars5.index],int)
                a.adverse=(a.bars5.low if s==1 else a.bars5.high).values
                a.failed=(a.bars5.close.values-a.pivot)*s<0
                band=(a.bars5.bollinger_upper if s==1 else a.bars5.bollinger_lower).values
                inside=(a.bars5.close.values-band)*s<=0
                a.weak=(a.bars5.rsi.values-row.rsi)*s<0
                a.conditions={1:inside,2:a.failed,3:(a.adverse-a.signal_edge)*s<0,4:(a.bars5.rsi.values-50)*s<0,
                  5:(a.bars5.close.values-a.bars5.open.values)*s<0,6:(inside|a.failed)&a.weak}
                a.preatr={};volume=[]
                for n in (7,14):
                    seq=[a.candles.get(t-q*M) for q in range(n+1,0,-1)]
                    if all(seq):
                        hi,lo,cl=([float(r[k]) for r in seq] for k in ['high','low','close'])
                        a.preatr[n]=np.mean([max(hi[i],cl[i-1])-min(lo[i],cl[i-1]) for i in range(1,len(seq))])
                volume=[float(a.candles[t-q*M]['volume']) for q in range(2,12) if t-q*M in a.candles]
                today=x.loc[p.starts[a.day]:t]
                a.features=dict(rsi=row.rsi,supertrend=row.supertrend_direction,distance_st=s*(row.close-row.supertrend),adx=row.adx,
                    atr=row.atr,natr=100*row.atr/row.close,expansion=row.expansion,width_pct=100*row.width,
                    body_pct=100*row.body,range_atr=(row.high-row.low)/row.atr,pivot=a.pivot,pivot_distance=s*(row.close-a.pivot),
                    pivot_atr=a.strength,prior_day=prior_day,prev_range=max(float(r['high']) for r in prev)-min(float(r['low']) for r in prev),
                    gap_pct=100*(today.open.iloc[0]/float(prev[-1]['close'])-1),opening5=today.high.iloc[0]-today.low.iloc[0],
                    relvol=a.volprev[0]/np.mean(volume) if len(volume)==10 and sum(volume)>0 else None,entry_hour=t.hour)
    print('Prepared',len(p.pool),'signals',flush=True)

def tag(rows):
    past={}
    days=set()
    for z in rows:
        k=z['day'],z['index'];prior_z=past.get(k,{})
        z.update(first_day=z['day'] not in days,reentry=bool(prior_z),prior_reason=prior_z.get('reason'),
            prior_net=prior_z.get('net'),same_side=z['side']==prior_z.get('side') if prior_z else None)
        past[k]=z;days.add(z['day'])
    return rows

def reconcile():
    global reference
    trades=pd.read_csv(prior/'strict_trades.csv')
    archived=pd.read_csv(prior/'slippage_latency_matrix.csv')
    checks=[];reference={}
    for n in bench:
        for r,i,j in grid:
            rows=tag(h.replay(old[n],i,j,r)[0])
            m=h.measured(n,rows)
            ref=archived[(archived.name==n)&(archived.delay==i)&(archived.rate==r)].iloc[0]
            rec=dict(name=n,rate=r,delay=i)
            for k in ['trades','wins','losses','net','mtm_dd','required','nov','dec','success','recovery','worst_day']:
                rec[k]=m[k];rec[k+'_diff']=m[k]-ref[k]
                assert abs(m[k]-ref[k])<.001,(n,k,m[k],ref[k])
            checks.append(rec)
            reference[n,r,i,j]=rows
            if (r,i,j)!=grid[0]:continue
            ledger=trades[trades.name==n].set_index('key')
            assert len(ledger)==len(rows)
            for z in rows:
                w=ledger.loc[z['key']]
                for k in 'signal entry exit symbol reason'.split():assert str(z[k])==str(w[k])
                for k in 'quantity buy sell entryfee exitfee net slippage'.split():assert abs(z[k]-w[k])<.001
    save('baseline_reconciliation',checks)
    print('Verified',len(checks),'archived cases',flush=True)

def mark(z,raw):
    px=h.price(raw,z['rate'],False,z['tick'])
    return (px-z['buy'])*z['quantity']-z['entryfee']-g.fee(z['index'],px,z['quantity'],False)

def episode(rows):
    x=p.path(rows);dd=x['drawdown'];eq=x['equity']
    b=int(np.argmax(dd));a=int(np.flatnonzero(eq[:b+1]==max(eq[:b+1]))[-1])
    above=np.flatnonzero(eq[b:]>=eq[a])
    end=b+int(above[0]) if len(above) else len(eq)-1
    return x,a,b,end,bool(len(above))

def reconstruct():
    episodes=[];items=[]
    for n in ['H2','P6','D50_3']:
        rows=reference[n,*grid[0]]
        x,a,b,end,recovered=episode(rows)
        if n=='H2':
            frame=pd.DataFrame({k:x[k] for k in ['equity','realized','unrealized','capital','high','drawdown','cash_used','minute_close']})
            frame['timestamp']=p.clock;frame['account']=frame.equity+300000
            save('drawdown_reconstruction',frame)
        episodes.append(dict(name=n,start=p.clock[a],trough=p.clock[b],recovered=p.clock[end] if recovered else None,
            start_pnl=x['equity'][a],trough_pnl=x['equity'][b],peak_equity=x['equity'][a]+300000,dd=x['drawdown'][b],
            realized_drop=x['realized'][a]-x['realized'][b],open_drop=x['unrealized'][a]-x['unrealized'][b],
            max_capital=x['capital'][a:end+1].max(),to_trough_capital=x['capital'][a:b+1].max(),underwater_sessions=len({t.date() for t in p.clock[a+1:end]}),
            underwater_minutes=end-a))
        for z in rows:
            path=p.path([z])['equity']
            amount=path[a]-path[b]
            if abs(amount)>.00001:items.append(dict(name=n,key=z['key'],index=z['index'],side=z['side'],entry=z['entry'],exit=z['exit'],
                reentry=z['reentry'],overlap=z['simultaneous'],peak_mark=path[a],trough_mark=path[b],contribution=amount,net=z['net']))
        assert abs(sum(w['contribution'] for w in items if w['name']==n)-x['drawdown'][b])<.001
    save('drawdown_root_cause_analysis',episodes);save('drawdown_contributors',items)
    print(episodes[0],flush=True)

def forensics():
    rows=reference['H2',*grid[0]]
    times=[1,3,5,10,15,20,30,45,60]
    zero={z['key']:z for z in h.replay(B,br=0)[0]}
    lag={z['key']:z for z in reference['H2',*grid[2]]}
    records=[];points=[]
    for z in rows:
        a=p.lookup[z['key']];j=z['j'];data=dict(z,**a.features)
        data['mae_minute']=np.argmin(np.r_[a.low[:j],a.open[j]])
        data['pivot_reversal']=any(a.failed[a.loc5<=j])
        data['signal_breach']=any(a.conditions[3][a.loc5<=j])
        data['already_open']=any(w['entry']<z['entry']<w['exit'] for w in rows)
        data['rule_active']=bool(z['d_activation'])
        data['delayed_net']=lag.get(a.key,{}).get('net')
        data['zero_slip_net']=zero.get(a.key,{}).get('net')
        for t in times:
            if t>=len(a.open):continue
            pnl=mark(z,a.open[t])
            points.append(dict(key=a.key,minute=t,premium=a.open[t],liquidation=pnl,counterfactual=t>j))
            if t<=j:data['pnl'+str(t)]=pnl
        for threshold in [5,10,15,20,25,30,40,50]:data['hit'+str(threshold)]=z['mfe_pct']>=threshold
        first=min(5,j)
        data.update(never_above=z['raw_high']<=z['buy'],positive_peak=z['max_net']>0,
            positive_first5=mark(z,max(a.high[:first]))>0,rapid_drop=min(a.low[:min(10,j)])<.9*z['buy'],
            extended=data['range_atr']>1.5,earlier_positive=any(data.get('pnl'+str(t),-1)>0 for t in times if t<j),
            plateau_minutes=z['after_peak'],activated=bool(z['d_activation']),delayed_entry=False)
        conditions=dict(A=mark(z,a.open[first])<0 and not data['hit5'],B=data['hit5'],C=z['simultaneous'],
            D=z['reentry'],E=data['expansion']>1.2 and data['pivot_reversal'],F=j>=30 and not data['hit5'],
            G=z['expiry_day'],H=(data['zero_slip_net'] or 0)>0 and z['net']<0)
        data.update(conditions)
        data['primary']=next((k for k in 'ABDGEFHC' if conditions[k]),'I') if z['net']<0 else 'win'
        records.append(data)
    df=pd.DataFrame(records)
    assert len(df)==33 and sum(df.net<0)==11
    save('all_33_trades_forensics',df);save('holding_checkpoints',points)
    save('all_11_losing_trades',df[df.net<0]);save('winning_trade_comparison',df[df.net>0])
    save('primary_losses',df[df.net<0].groupby('primary').net.agg(['count','sum']).reset_index())
    df['sideways']=df.adx<20;df['weak_break']=df.pivot_atr<.5;df['low_vol']=df.expansion<.8
    df['high_vol']=df.expansion>1.2;df['opening_reversal']=(df.entry_hour==9)&df.pivot_reversal;df['late']=df.entry_hour>=13
    summary=[]
    for win,sub in df.groupby(df.net>0):
        for k in sub.select_dtypes(include=['number','bool']):
            s=sub[k].dropna().astype(float)
            summary.append(dict(winner=win,feature=k,count=len(s),mean=s.mean(),median=s.median(),q25=s.quantile(.25),q75=s.quantile(.75)))
    save('market_regime_analysis',summary)
    reconstruct()

def first_sequence(times,condition,count,entry):
    consecutive=0
    for t,ok in zip(times,condition):
        if t-5<entry:continue
        consecutive=consecutive+1 if ok else 0
        if consecutive>=count:return int(t)

def next_stop(a,z,c):
    i=z['i'];s=a.sign
    if 'early' in c:return first_sequence(a.loc5,a.conditions[c['early']],c['confirm'],i)
    if 'spot' in c or 'swing' in c:
        price=a.sw if 'swing' in c else a.initial.close-s*a.initial.atr*c['spot']
        return first_sequence(a.loc5,(a.adverse-price)*s<=0,1,i)
    if 'check' in c:
        t=i+c['check']
        if t>=len(a.close):return
        k=np.searchsorted(a.loc5,t,side='right')-1
        condition=c['condition']
        if condition=='pivot':ok=k>=0 and a.failed[k]
        elif condition=='weak':ok=max(a.high[i:t])<=z['buy'] and k>=0 and a.weak[k]
        else:ok=a.close[t-1]<z['buy']*{'below':1,'down5':.95,'down10':.90}[condition]
        return t if ok else None

def lock_level(b,be,peak,tick,key):
    return max([0]+[be if k=='cost' else g.up(b*(1+k/100),tick) for t,k in progress[key] if peak>=b*(1+t/100)-1e-9])
def hit(a,j,i,stop):
    if stop and a.low[j]<=stop:return j if j>i and a.open[j]<=stop else j+1

def order(a,c,i,d,r,lots):
    z=h.order(a,c|dict(lots=lots),i,d,r,r,False,'',False)
    candidate=next_stop(a,z,c)
    label='early' if 'early' in c else 'checkpoint' if 'check' in c else 'structure'
    if 'prog' in c or 'atr' in c:
        stop=g.up(z['buy']-a.preatr[c['atr']]*c['mult'],a.tick) if 'atr' in c else 0
        peak=0
        for j in range(i,int((z['decision']-a.t)/M)):
            t=hit(a,j,i,stop)
            if t:
                candidate=t
                label='progressive' if 'prog' in c else 'option_ATR'
                z.update(stop=stop,trigger=a.times[t])
                break
            if 'prog' in c and a.high[j]>peak:
                peak=a.high[j]
                new=lock_level(z['buy'],z['be'],peak,a.tick,c['prog'])
                if new and not stop:z['lock_activation']=a.times[j+1]
                if new>stop and a.low[j]<=new:z['ambiguous']+=1
                stop=max(new,stop)
    if candidate and a.start+candidate<=365 and a.times[candidate]<z['decision']:
        z['decision']=a.times[candidate]
        h.close(z,a,min(candidate+d,365-a.start),label,False)
    return z

def allowed(a,c,history):
    if not history:return True
    z=history[-1];loss=z['net']<0
    rule=c.get('re')
    if c.get('once') or (rule=='max2' and len(history)>=2):return False
    if loss and (rule=='loss' or a.t-z['exit']<c.get('cool',0)*M):return False
    if rule=='fresh':return a.fresh
    if rule=='swing':return a.cross and a.swing_time>z['exit']
    if rule=='failure' and loss and a.side==z['side']:
        prev=p.lookup[z['key']]
        sel=(prev.loc5>z['i'])&(prev.loc5<=z['j'])
        if np.any((prev.failed|prev.conditions[3])[sel]):return False
    return True

def run(c,r=.0025,i=0,d=0,cash=300000):
    if not set(c)&{'prog','atr','early','check','spot','swing','policy','tie','re','cool','peak','eligible'}:
        rows,events,skips=h.replay(c,i,d,r,cash=cash)
        return tag(rows),events,skips
    rows=[];events=[];reject=Counter()
    for day in p.days:
        live={};waiting={};history=defaultdict(list)
        high=real=0;streak=0;halt=False;event=None
        for m in range(366):
            gone=set()
            if 'peak' in c and not halt and live:
                value=real+sum(mark(z,p.lookup[z['key']].close[m-p.lookup[z['key']].start-1]) for z in live.values())
                high=max(high,value)
                floor=high*(1-c['give']/100)
                if high>=c['peak'] and value<=floor:
                    halt=True;waiting.clear()
                    event=dict(day=day,time=p.starts[day]+m*M,peak=high,mark=value,floor=floor)
                    for z in live.values():
                        a=p.lookup[z['key']]
                        if min(365,m+d)<z['finish']:
                            z.update(decision=p.starts[day]+m*M)
                            h.close(z,a,m+d-a.start,'daily',False)
            for idx,z in list(live.items()):
                if z['finish']!=m:continue
                del live[idx];gone.add(idx);history[idx].append(z)
                real+=z['net'];cash+=z['cost']+z['entryfee']+z['net']
                streak=streak+1 if z['net']<0 else 0
                if c.get('re')=='streak' and streak>=2:halt=True;waiting.clear()
            if 'peak' in c and gone and not live and not halt:
                high=max(high,real)
                floor=high*(1-c['give']/100)
                if high>=c['peak'] and real<=floor:
                    halt=True;waiting.clear()
                    event=dict(day=day,time=p.starts[day]+m*M,peak=high,mark=real,floor=floor)
            if halt:continue
            if not waiting and not p.signals[day,m]:continue
            signals=[]
            for a in p.signals[day,m]:
                if a.idx in live or a.idx in gone or a.idx in waiting:continue
                if a.idx=='SENSEX' and a.expiry[:10]==day:continue
                if c.get('atr',c.get('eligible')) and c.get('atr',c.get('eligible')) not in a.preatr:
                    reject['unavailable']+=1;continue
                if allowed(a,c,history[a.idx]):signals.append(a)
            if 'tie' in c and len(signals)>1:
                signals=[min(signals,key=lambda a:(-a.strength,a.idx) if c['tie']=='strength' else (a.idx!=c['tie'],a.idx))]
            for a in signals:waiting[a.idx]=a
            for idx,a in list(waiting.items()):
                if m!=a.start+i:continue
                del waiting[idx]
                correlated=[z for z in live.values() if z['side']==a.side]
                policy=c.get('policy')
                if policy=='same' and correlated:continue
                if policy=='losing' and any((not c.get('allow_ties') if z['start']>=a.start else mark(z,p.lookup[z['key']].close[a.start-p.lookup[z['key']].start-1])<0) for z in correlated):continue
                if policy=='armed' and any(not z['d_activation'] or z['d_activation']>a.t for z in live.values()):continue
                lots=1 if policy=='reduce' and correlated else 2
                if a.volprev[i]<a.q//2*lots:reject['volume']+=1;continue
                z=order(a,c,i,d,r,lots)
                debit=z['cost']+z['entryfee']
                if cash<debit:reject['cash']+=1;continue
                cash-=debit;rows.append(z);live[idx]=z
        if event:events.append(dict(event,actual=real,overshoot=max(0,event['floor']-real)))
        assert not live and not waiting and cash>=0
    return tag(rows),events,reject

def stats(name,rows,base):
    m=h.measured(name,rows)
    x=g.daily(rows);y=g.daily(base)
    dd=p.path(rows)['drawdown']
    underwater=np.flatnonzero(np.r_[True,dd<=0,True])
    duration=max(np.diff(underwater))-1
    matched={z['key']:z for z in rows}
    winners=[z for z in base if z['net']>0]
    diff=h.diff(base,rows)
    m.update(diff)
    m.update(drawdown_duration=duration,ex_worst=m['net']-min(x),repeat_net=sum(z['net'] for z in rows if z['reentry']),
        repeats=sum(z['reentry'] for z in rows),D_armed=sum(bool(z['d_activation']) for z in rows),
        retained_winners=sum(matched.get(z['key'],{}).get('net',0)>0 for z in winners),
        unchanged_winners=sum(matched.get(z['key'],{}).get('net')==z['net'] for z in winners),
        big_missed=sum(z['net']>=10000 and matched.get(z['key'],{}).get('net',0)<10000 for z in winners),
        losses_prevented=sum(z['net']<0 and matched.get(z['key'],{}).get('net',0)>=0 for z in base),
        saved_losing_days=(x-y)[y<0].sum(),sacrificed_winning_days=(y-x)[y>0].sum(),net_change=m['net']-y.sum(),
        dd_reduction=p.path(base)['drawdown'].max()-m['mtm_dd'])
    for t in [2000,3000,5000,10000,-5000,-10000]:
        col=('gain' if t>0 else 'loss')+str(abs(t))
        m[col]=int(sum(x>=t if t>0 else x<=t))
        m[col+'_active']=100*g.ratio(m[col],m['active']);m[col+'_all']=100*m[col]/len(x)
    return m

def assess():
    gr=groups();configs={};registry=[];results={};runs={};unique={};events=[];screens=[]
    known={signature(c):n for n,c in old.items()}
    priorrows=pd.read_csv(prior/'screening_stresses.csv')
    def evaluate(n,c,group):
        key=signature(c);source=known.get(key,'')
        if c.get('fixed') in [15,20,25] or c.get('limit') in [5000,7500,10000,12500]:
            if len(c)==4:source='6.5 risk overlay'
        alias=unique.setdefault(key,n)
        registry.append(dict(name=n,group=group,definition=key,equivalent=alias,prior=source,
            status='alias' if alias!=n else 'prior with additional diagnostics' if source else 'new full H2 configuration'))
        configs[n]=c
        if alias!=n:
            results[n]=dict(results[alias],name=n);runs[n]=runs[alias];return
        scenarios=[]
        for idx,(r,i,d) in enumerate(grid):
            base=reference['H2',r,i,d]
            if n in bench:rows=reference[n,r,i,d];ev=[];skips={}
            else:rows,ev,skips=run(c,r,i,d)
            if idx==0:runs[n]=rows
            m=stats(n,rows,base)
            if source and source!='6.5 risk overlay':
                actual=json.loads((prior/'selection.json').read_text())['aliases'].get(source,source)
                match=priorrows[(priorrows.name==actual)&(priorrows.scenario=={'lag1':'delay1','lag2':'delay2'}.get(labels[idx],labels[idx]))]
                if len(match):assert abs(m['net']-match.net.iloc[0])<.01,(n,labels[idx],match.net.iloc[0],m['net'])
            screens.append(dict(scenario=labels[idx],missing_atr=skips.get('unavailable',0),**m))
            events.extend(dict(name=n,scenario=labels[idx],**x) for x in ev)
            scenarios.append(m)
        m=scenarios[0]
        for lab,b in zip(labels[1:],scenarios[1:]):
            m[lab]=b['net'];m[lab+'_retention']=g.ratio(b['net'],m['net'])
        m['floor']=min(a['net'] for a in scenarios);m['stress_dd']=max(a['mtm_dd'] for a in scenarios)
        m['score']=g.ratio(m['floor'],m['stress_dd'])
        m['primary']=bool(m['net']>=.9*191141.47 and m['mtm_dd']<25000 and m['worst_day']>-10000 and m['win_pct']>=70 and m['recovery']>6 and min(m['nov'],m['dec'])>0)
        m['robust']=bool(m['half_retention']>=.90 and m['lag1_retention']>=.85 and min(m['lag2_retention'],m['both_retention'])>=.8 and min(m['ex_day'],m['onepct'])>0)
        results[n]=m
    def rank(names):
        return sorted(names,key=lambda n:(-results[n]['score'],len(configs[n]),n))
    for group,items in gr.items():
        if group=='improved_h2_leaderboard':break
        print(group,flush=True)
        for n,c in items.items():evaluate(n,c,group)
    for k in [7,14]:evaluate('Eligible'+str(k),B|dict(eligible=k),'ATR matched')
    independent=list(unique.values())[len(bench):]
    allocation=[*gr['correlated_exposure_results'],*gr['reentry_analysis']]
    def choose(names):
        good=[n for n in names if n in independent and not n.startswith('Eligible') and 'index' not in configs[n] and results[n]['net']>=.75*results['H2']['net'] and results[n]['net_change'].__abs__()>.01 and min(results[n]['nov'],results[n]['dec'])>0]
        return rank(good)[0] if good else 'H2'
    left=choose([n for k in ['breakout_failure_results','early_momentum_results','profit_protection_results','atr_stop_results'] for n in gr[k]])
    right=choose(allocation)
    combos=gr['improved_h2_leaderboard']
    combos['H2-Q']=configs[left]|configs[right]
    for n,c in combos.items():evaluate(n,c,'improved_h2_leaderboard')
    for group,items in gr.items():
        sub=pd.DataFrame([results[n] for n in items])
        save(group,sub.sort_values('score',ascending=False))
    pool=[n for n in unique.values() if n not in bench and not n.startswith('Eligible')]
    def select(names):
        valid=[n for n in names if results[n]['net']>=.9*results['H2']['net'] and min(results[n]['nov'],results[n]['dec'])>0 and results[n]['both_retention']>=.8 and abs(results[n]['net_change'])>.01]
        return rank(valid)[0] if valid else 'H2'
    winner=select(pool);named=select(combos)
    short=list(dict.fromkeys([*bench,*[unique[signature(c)] for c in combos.values()],winner,rank(pool)[0],max(pool,key=lambda n:results[n]['both']),max(pool,key=lambda n:results[n]['recovery']),min(pool,key=lambda n:results[n]['mtm_dd'])]))
    choice=dict(configs=configs,short=short,winner=winner,named=named,Q=[left,right],unique=list(unique.values()))
    (out/'selection.json').write_text(json.dumps(choice,indent=2))
    save('research_registry',registry);save('daily_halts',events);save('screening',screens)
    save('all_results',pd.DataFrame(results.values()).sort_values('score',ascending=False))
    save('matched_atr',[dict(name=n,eligible='Eligible'+str(c['atr']),incremental_net=results[n]['net']-results['Eligible'+str(c['atr'])]['net'],dd_change=results[n]['mtm_dd']-results['Eligible'+str(c['atr'])]['mtm_dd']) for n,c in configs.items() if 'atr' in c])
    print(winner,named,left,right,len(unique),short,flush=True)
    return choice,results,runs

def stress(study):
    choice,results,runs=study
    cases=[(r,i,d) for r in (.001,.0025,.005,.0075,.01,.015) for i,d in itertools.product(range(3),repeat=2)]
    screens=read('screening')
    cached={(z['name'],z['scenario']):z for z in screens.to_dict('records')}
    matrix=[];capital=[]
    for n in choice['short']:
        print('Stress',n,flush=True)
        c=choice['configs'][n]
        for case in cases:
            r,i,d=case
            if case in grid:
                m=cached[n,labels[grid.index(case)]].copy()
                m.pop('scenario',None)
            else:
                rows=run(c,r,i,d)[0]
                m=h.measured(n,rows)
                m.update(repeats=sum(z['reentry'] for z in rows),repeat_net=sum(z['net'] for z in rows if z['reentry']),
                    D_armed=sum(bool(z['d_activation']) for z in rows))
            for k in list(m):
                if k not in ['name','trades','wins','losses','win_pct','net','mtm_dd','avg_minutes','worst_day','recovery','repeats','repeat_net','D_armed','activations','required','charges','slippage','volume_flags','success']:m.pop(k)
            if case in grid:
                # Reuse signal set comparisons already calculated against H2 where possible.
                rows=reference[n,*case] if n in bench else run(c,r,i,d)[0]
            keys={z['key'] for z in rows}
            base={z['key'] for z in runs[n]}
            matrix.append(dict(rate=r,entry=i,exit=d,retention=g.ratio(m['net'],results[n]['net']),added=len(keys-base),removed=len(base-keys),**m))
    save('execution_stress_matrix',matrix)
    for n in choice['unique']:
        c=choice['configs'][n]
        for cash in capitals:
            if cash>=results[n]['required']:
                rows=runs[n];m=results[n];skips={}
            else:
                rows,_,skips=run(c,cash=cash)
                m=h.measured(n,rows)
            x=p.path(rows)
            assert max(x['cash_used'])<=cash+.01
            premium=np.zeros(len(p.clock))
            for z in rows:
                start=p.days.index(z['day'])*375+z['start']
                premium[start:start+z['minutes']]+=z['cost']
            capital.append(dict(name=n,cash=cash,filled=len(rows),rejected=skips.get('cash',0),insufficient=bool(skips.get('cash',0)),
              net=m['net'],ending=cash+m['net'],premium=max(premium),max_deployed=m['max_deployed'],required=m['required'],
              full_path_min=results[n]['required'],mtm_dd=m['mtm_dd'],dd_pct=100*m['mtm_dd']/cash,worst_day=m['worst_day'],
              daily_loss_pct=-100*m['worst_day']/cash,positions=m['max_positions'],overlapping=sum(z['simultaneous'] for z in rows),
              illustrative_min=max(m['required'],10*m['mtm_dd'],-20*m['worst_day']),recovery=m['recovery']))
    save('capital_requirement_analysis',capital)

def stability(study):
    choice,results,runs=study
    samples=[];comparisons=[];daily=[];concentration=[];targets=[];vol=[];draws={}
    baselines={n:g.daily(rows) for n,rows in runs.items()}
    for n,y in baselines.items():
        m=results[n]
        daily.extend(dict(name=n,session=date,net=x,omit_net=sum(y)-x) for date,x in zip(p.days,y))
        concentration.append({k:m[k] for k in ['name','net','ex_day','ex_worst','ex_best','ex_three','best_share','top3_share']})
        for t in ['gain2000','gain3000','gain5000','gain10000','loss5000','loss10000']:
            targets.append(dict(name=n,target=t,count=m[t],active_pct=m[t+'_active'],session_pct=m[t+'_all']))
    for block in (1,3,5):
        rng=np.random.default_rng(660026+block)
        idx=(rng.integers(26,size=(10000,math.ceil(26/block),1))+np.arange(block))%26
        idx=idx.reshape(10000,-1)[:,:26]
        for n in choice['short']:
            eq=np.c_[np.zeros(len(idx)),baselines[n][idx].cumsum(axis=1)]
            dd=(np.maximum.accumulate(eq,axis=1)-eq).max(axis=1);net=eq[:,-1]
            if block==3:draws[n]=dd
            samples.append(dict(name=n,block=block,trials=len(net),median=np.median(net),p05=np.percentile(net,5),
                dd95=np.percentile(dd,95),dd99=np.percentile(dd,99),p_loss=np.mean(net<0),
                **{f'p_dd_{x}':np.mean(dd>x) for x in (20000,30000,40000,50000)}))
            for b in ['H2','P6-R','T10']:
                delta=net-baselines[b][idx].sum(axis=1)
                comparisons.append(dict(name=n,control=b,block=block,equal_cap=choice['configs'][n].get('cap')==choice['configs'][b].get('cap'),
                    median=np.median(delta),p025=np.percentile(delta,2.5),p975=np.percentile(delta,97.5),positive=np.mean(delta>.001)))
    save('monte_carlo_results',samples);save('paired_bootstrap_results',comparisons)
    save('daily_target_analysis',targets);save('winner_concentration',concentration);save('leave_one_out',daily)
    save('monthly_performance',[dict(name=k,nov=m['nov'],dec=m['dec'],net=m['net']) for k,m in results.items()])
    save('trade_ledger',[dict(name=n,**z) for n in choice['unique'] for z in runs[n]])
    sets=[['Fixed'+str(x) for x in [10,15,20,25,30]],['Loss'+str(x) for x in [5000,7500,10000,12500,15000]],['R4','R5','R6'],
        ['Spot14x1','Spot14x1.5','Spot14x2'],['L2','L4'],['L3','L5','L6'],['L7','L8']]
    sets+=[[f'Opt{n}x{m}' for m in [1.5,2,2.5]] for n in (7,14)]
    sets+=[[f'M{t}_{k}' for t in [5,10,15,20,30]] for k in ['below','down5','down10','pivot','weak']]
    sets+=[[f'Peak{t}_{k}' for k in [25,40,50]] for t in [10000,15000,20000,30000]]
    sets+=[[f'E{i}_1',f'E{i}_2'] for i in [1,2,3,4,6]]
    for names in sets:
        for i,n in enumerate(names):
            adj=names[max(0,i-1):i+2]
            vol.append(dict(name=n,cells=' '.join(adj),net=results[n]['net'],min_net=min(results[x]['net'] for x in adj),
                max_dd=max(results[x]['mtm_dd'] for x in adj),min_floor=min(results[x]['floor'] for x in adj)))
    save('parameter_stability',vol)
    # Verify exact prior settings and isolate changed signal membership.
    previous=[]
    for n,c in old.items():
        previous.append(dict(phase='6.5',name=n,definition=signature(c)))
    for k,group in json.loads((h.prior/'research_configuration.json').read_text())['groups'].items():
        previous.extend(dict(phase='6',name=n,definition=signature(c)) for n,c in group.items())
    for n,c in f.P.items():previous.append(dict(phase='5',name=n,definition=signature(c)))
    save('prior_experiments',previous)
    for n in ('C11','C6','C7','C10','H2-Q'):
        by={z['key']:z for z in runs[n]};base={z['key']:z for z in runs['H2']}
        save('changes_'+n,[dict(key=k,base=base.get(k,{}).get('net',0),new=by.get(k,{}).get('net',0)) for k in sorted(by.keys()|base.keys()) if not by.get(k) or not base.get(k) or by[k]['net']!=base[k]['net']])
    return draws

def charts(study,draws):
    from html import escape
    import xml.etree.ElementTree as ET
    folder=out/'charts';folder.mkdir(exist_ok=True)
    choice,results,runs=study
    ns=['H2','C11','P6-R','C7','T10']
    palette=['#365d8d','#c04e24','#7749aa','#00816e','#947017']
    def header(title,caption):
        return ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="560" viewBox="0 0 1050 560" font-family="Segoe UI,sans-serif" fill="#133047"><rect width="100%" height="100%" fill="#f6f9fb"/>',
            f'<text x="36" y="44" font-size="25" font-weight="bold">{escape(title)}</text><text x="36" y="74">{escape(caption)}</text>']
    def end(key,s):
        s.append('<text x="36" y="540" font-size="13">KINGMAKER   /   6.6      •      DEVELOPMENT SAMPLE    /    NOV–DEC 2026</text></svg>')
        svg=''.join(s);ET.fromstring(svg)
        (folder/(key+'.svg')).write_text(svg,encoding='utf8')
    def heat(key,title,df,caption):
        s=header(title,caption)
        low=np.nanmin(df.values);high=np.nanmax(df.values)
        w=848/len(df.columns);h=364/len(df)
        for i,(label,row) in enumerate(df.iterrows()):
            y=133+i*h
            s.append(f'<text x="125" y="{y+h*.6}" text-anchor="end">{label}</text>')
            for j,(k,value) in enumerate(row.items()):
                x=150+j*w
                if i==0:s.append(f'<text x="{x+w/2}" y="118" text-anchor="middle">{k}</text>')
                if not np.isfinite(value):continue
                t=(value-low)/max(1,high-low)
                s.append(f'<rect x="{x}" y="{y}" width="{w-3}" height="{h-3}" fill="#00605c" opacity="{.1+.9*t}"/><text x="{x+w/2}" y="{y+h*.6}" text-anchor="middle" fill="{"white" if t>.5 else "#0c2e41"}">{value/1000:.1f}</text>')
        end(key,s)
    def plot(key,title,caption,data,labels=None,style='line'):
        s=header(title,caption)
        y=np.concatenate([np.asarray(w) for x,w in data.values()]);x=np.concatenate([np.asarray(x) for x,w in data.values()])
        lo=min(0,min(y));hi=max(0,max(y))
        X=lambda a:130+840*(a-minx)/max(1e-8,maxx-minx)
        minx,maxx=min(x),max(x)
        Y=lambda b:463-317*(b-lo)/max(.001,hi-lo)
        for q in np.linspace(lo,hi,6):
            s.append(f'<path d="M100 {Y(q)}H1000" stroke="#cedde5"/><text x="91" y="{Y(q)+5}" text-anchor="end" font-size="13">{q:,.0f}</text>')
        s.append(f'<path d="M100 {Y(0)}H1000" stroke="#748fa0"/>')
        for i,(name,(xx,yy)) in enumerate(data.items()):
            color=palette[i%5]
            s.append(f'<text x="{104+170*i}" y="113" fill="{color}" font-weight="bold">{escape(name)}</text>')
            if style=='line':
                pts=' '.join(f'{X(a):.2f},{Y(b):.2f}' for a,b in zip(xx,yy))
                s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.1"/>')
            else:
                width=min(42,725/len(xx)/len(data))
                for a,b in zip(xx,yy):
                    if style=='scatter':s.append(f'<circle cx="{X(a)}" cy="{Y(b)}" r="4" fill="{color}" opacity=".7"><title>{a:,.2f}, {b:,.2f}</title></circle>')
                    else:s.append(f'<rect x="{X(a)+(i-len(data)/2)*width}" y="{min(Y(0),Y(b))}" width="{width}" height="{abs(Y(b)-Y(0))}" fill="{color}"><title>{b:,.2f}</title></rect>')
        if labels is None:labels=[(a,f'{a:,.1f}') for a in np.linspace(minx,maxx,6)]
        for a,k in labels:s.append(f'<text x="{X(a)}" y="493" font-size="12" text-anchor="middle">{escape(str(k))}</text>')
        end(key,s)
    def seq(x):return np.arange(len(x)),x

    mat=read('execution_stress_matrix')
    for n in choice['short']:
        df=mat[mat.name==n].copy()
        df['lag']=df.entry.astype(str)+'/'+df.exit.astype(str)
        z=df.pivot(index='rate',columns='lag',values='net')
        z.index=[f'{x:.2%}' for x in z.index]
        heat('stress_'+n,n+'   /   Execution sensitivity',z,'Net in INR thousands. Rows are per-side slippage. Columns show entry / exit delays in minutes.')
    paths={n:p.path(runs[n]) for n in ns}
    labels=[(k*375,d[5:]) for k,d in enumerate(p.days) if k%3==0]
    plot('equity','H2 cumulative profit','Open-mark equity change in INR by date',{'H2':seq(paths['H2']['equity'])},labels)
    plot('portfolios','Portfolio histories','Cumulative open-mark P&L in INR by date',{n:seq(paths[n]['equity']) for n in ns},labels)
    plot('drawdown','H2 drawdown reconstruction','INR below running maximum by date',{n:seq(paths[n]['drawdown']) for n in ns[:2]},labels)
    losses=[z for z in runs['H2'] if z['net']<0]
    for k in range(0,11,4):
        plot('losers_'+str(k//4+1),'Losing premium paths','Premium change (%) from buy by minutes held, excluding intrabar extremes',
            {z['day'][5:]+' '+z['index']:seq(100*(np.r_[p.lookup[z['key']].close[:z['j']],z['sell']]/z['buy']-1)) for z in losses[k:k+4]})
    w=read('all_33_trades_forensics')
    buckets={'Winners':w[w.net>0],'Losses':w[w.net<0]}
    plot('excursion','Favourable and adverse premium movement','Horizontal adverse magnitude (%) and vertical favourable excursion (%)',{k:(-z.mae_pct,z.mfe_pct) for k,z in buckets.items()},style='scatter')
    for key,title,bags in [('giveback','Giveback from best option mark',{k:z.giveback for k,z in buckets.items()}),
                            ('bootstrap','Three-session block drawdowns',{n:draws[n] for n in ns[:2]})]:
        edges=np.linspace(0,max(map(max,bags.values())),19)
        plot(key,title,'Count by INR bin midpoint',{k:((edges[1:]+edges[:-1])/2,np.histogram(x,edges)[0]) for k,x in bags.items()},style='bar')
    for field,title in [('simultaneous','Trade contribution by overlap'),('reentry','First and repeat entries')]:
        plot(field,title,'INR summed across trades, classified by any overlap or same-index repeat',
             {k:seq([z[z[field]==q].net.sum() for q in [False,True]]) for k,z in buckets.items()},
             [(0,'Solo' if field=='simultaneous' else 'First'),(1,'Overlap' if field=='simultaneous' else 'Repeat')],'bar')
    for key,title,names in [('stops','Fixed premium stops',['H2','Fixed10','Fixed15','Fixed20','Fixed25','Fixed30']),
                     ('locks','Profit protection',['H2']+['L'+str(k) for k in range(1,10)]+['ProgA','ProgB','ProgC'])]:
        plot(key,title,'Net INR, combined stress and drawdown by rule',{k:seq([results[n][k] for n in names]) for k in ['net','both','mtm_dd']},list(enumerate(names)),'bar')
    df=read('all_results')
    df=df[df.name.isin(choice['unique'])]
    plot('risk','Return versus risk','MTM drawdown horizontally and net P&L vertically, INR',{'Distinct rules':(df.mtm_dd,df.net),'H2':([results['H2']['mtm_dd']],[results['H2']['net']]),'C11':([results['C11']['mtm_dd']],[results['C11']['net']])},style='scatter')
    cap=read('capital_requirement_analysis')
    plot('capital','Starting cash versus maximum drawdown','Starting cash in INR horizontally, drawdown as a percentage of cash vertically',
        {n:(cap[cap.name==n].cash,cap[cap.name==n].dd_pct) for n in ns},[(x,str(x//1000)+'k') for x in capitals])

def supplemental(study):
    choice,results,runs=study
    diagnostics=[]
    for n,cash in [('Spot14x2',50000),('F0111',100000),('C11',100000),('H2',100000),('C10',50000),('T10',50000),('T8',50000)]:
        for r,i,d in grid:
            rows,_,skip=run(choice['configs'][n],r,i,d,cash)
            diagnostics.append(dict(cash=cash,rate=r,delay=i,rejections=skip.get('cash',0),**h.measured(n,rows)))
    save('funded_stress_checks',diagnostics)
    surf=read('execution_stress_matrix')
    capital=[]
    for n in choice['short']:
        x=surf[surf.name==n]
        capital.append(dict(name=n,min_net=x.net.min(),max_dd=x.mtm_dd.max(),worst_daily=x.worst_day.min(),
            max_required=x.required.max(),illustrative_risk_capital=max(10*x.mtm_dd.max(),-20*x.worst_day.min(),x.required.max())))
    save('stress_extremes',capital)
    first=read('all_33_trades_forensics')
    save('loser_comparison',[dict(name=n,key=z['key'],original=z['net'],new=next((w['net'] for w in runs[n] if w['key']==z['key']),None)) for n in choice['unique'] for z in runs['H2'] if z['net']<0])
    save('exposure_attribution',first.groupby(['simultaneous','reentry',first.net.gt(0).rename('winner')]).net.agg(['sum','count']).reset_index())
    save('drawdown_by_group',[dict(dimension=col,value=key,amount=part.contribution.sum()) for col in ['index','side','overlap','reentry'] for key,part in read('drawdown_contributors').query("name=='H2'").groupby(col)])
    save('path_equivalents',[dict(name=n,identical_normal_path_to=next(k for k in runs if [(x['key'],x['quantity'],x['exit'],x['net']) for x in runs[k]]==[(x['key'],x['quantity'],x['exit'],x['net']) for x in rows])) for n,rows in runs.items()])

def testing():
    import test_kingmaker_phase6_6 as t
    t.j=sys.modules[__name__]
    stream=io.StringIO()
    r=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
    (out/'automated_test_results.txt').write_text(stream.getvalue(),encoding='utf8')
    if not r.wasSuccessful():raise AssertionError(stream.getvalue())
    print(r.testsRun,'tests passed')

def audit(study):
    choice,results,runs=study
    ties=[]
    for r,i,d in grid:
        z=run(choice['configs']['C11']|dict(allow_ties=True),r,i,d)[0]
        ties.append(dict(rate=r,lag=i,**h.measured('post_selection_C11_allow_ties',z)))
    save('tie_sensitivity',ties)
    oldrisk=pd.read_csv(prior/'risk_control_results.csv')
    audit=[]
    for rec in oldrisk[oldrisk.name=='H2'].to_dict('records'):
        n=('Fixed' if rec['control']=='fixed' else 'Loss')+str(int(rec['value']))
        m=results[n]
        val=m['both' if rec['delay'] else 'net']
        audit.append(dict(name=n,lag=rec['delay'],old=rec['net'],current=val,difference=val-rec['net']))
    save('prior_control_checks',audit)
    assert all(abs(x['difference'])<.01 for x in audit)
    summary=[]
    for n in choice['unique']:
        winners=[z for z in runs['H2'] if z['net']>0]
        by={z['key']:z for z in runs[n]}
        early=[z for z in winners if z['key'] in by and by[z['key']]['exit']<z['exit']]
        summary.append(dict(name=n,early_winners=len(early),early_loss=sum(by[z['key']]['net']<=0 for z in early),
            early_winner_cost=sum(z['net']-by[z['key']]['net'] for z in early),missed_winners=sum(z['key'] not in by for z in winners),
            reentry_losses=sum(min(z['net'],0) for z in runs[n] if z['reentry'])))
    save('false_exits',summary)
    # Keep original module hashes and historical documents independently auditable.
    manifest=json.loads((out/'research_configuration.json').read_text())
    assert digest(out/'research_configuration.json')==(out/'plan.sha256').read_text()
    after=g.hashes()
    info=[dict(file=k,before=w,after=after[k],match=w==after[k]) for k,w in manifest['hashes'].items()]
    info.extend(dict(file=x.file,before=x.sha256,after=digest(Path(x.file)),match=digest(Path(x.file))==x.sha256) for x in read('previous_research_inventory').itertuples())
    save('source_integrity',info)
    assert all(z['match'] for z in info)

def report(study):
    choice,results,runs=study
    table=g.table
    board=read('all_results').set_index('name')
    focus=board.loc[['P6','P6-R','D50_3','H2','T10','F0111','T8','C11','H2-I','H2-O','H2-P','C10','H2-Q']].reset_index()
    save('comparison',focus)
    x=read('all_11_losing_trades')
    screen=read('screening')
    matched=read('matched_atr')
    d=read('drawdown_contributors').query("name=='H2'")
    daily=read('leave_one_out').pivot(index='session',columns='name',values='net')
    changed=daily[daily.H2!=daily.C11].reset_index()
    capital=read('capital_requirement_analysis')
    sim=read('monte_carlo_results')
    counts=read('research_registry').status.value_counts()
    combos=read('improved_h2_leaderboard')
    charts='\n\n'.join(f'![{x.stem}](charts/{x.name})' for x in sorted((out/'charts').glob('*.svg')))
    forward={'H2':'control','C11':'same-direction conditional second entry','F0111':'prior execution control',
        'P6-R':'prior lock control','T10':'daily two-lot control','C7':'daily two-lot H2','C10':'single-index comparison'}
    freeze=dict(after='2026-12-26',rules={n:choice['configs'][n] for n in forward},roles=forward,capital=300000,
        min_months=6,min_trades=100,dt='IST',hashes={x.name:digest(x) for x in [Path(__file__),f.ROOT/'test_kingmaker_phase6_6.py',out/'research_configuration.json']})
    (out/'paper_freeze.json').write_text(json.dumps(freeze,indent=2),encoding='utf8')
    (out/'paper_forward_recommendation.md').write_text("""# Paired paper validation

Keep original H2 unchanged. Freeze paper_freeze.json, the preregistration and the source hashes before observing new sessions. The sample through December 24 was reused extensively. No independent result or running monitor is claimed.

The prespecified hypothesis is that C11 reduces paired peak drawdown and worst-day losses while retaining at least 90% of H2 net. NIFTY has first priority at a tie. Do not enter a second same-direction index until the first has a completed post-entry quote interval with nonnegative net liquidation value. Log simultaneous candidates, skipped orders and subsequent re-entry opportunities. Run F0111 and P6-R as contextual comparisons, C10 as a separate single-index risk comparison and T10 against C7 under an identical two-lot daily cap. Do not promote the tie diagnostic.

Use independent 300,000 INR paper ledgers and identical unseen sessions. Log actual exchange and receipt timestamps, decision time, depth, fees, adverse moves, partial fills and gaps. Prioritize first eligible executable depth rather than candle highs. Keep a separate 0.50% per-side adverse shadow book. Do not charge spreads twice. Reconcile positions and cash daily. Log and investigate unresolved exits. Record real minute MTM and drawdown separately from closing equity.

Collect at least six full unseen months and 100 completed trades per arm. Review without changing rules at 25, 50, 75 and 100 trades. Require positive paired evidence, positive net expectancy, profit factor above 1.5, positive stressed net, positive net without the three largest winners and no unresolved data or fill defects. Treat 25,000 MTM drawdown and 10,000 daily loss as study failure thresholds, not assumed exit fills. Review concentration and sensitivity to tie timing before any decision. Parameter changes require a new holdout. No live execution is authorized.
""",encoding='utf8')
    report=f"""# KINGMAKER Phase 6.6 | H2 drawdown and capital protection

**Keep H2 unchanged. Test the handling of simultaneous signals on unseen paper data.** No full-path configuration met both 90% retention and drawdown below 25,000. No configuration met all targets. All numbers below use INR, IST and development data. The exception at 50,000 starting cash changes the traded sample through cash rejections.

## Executive comparison

{table(focus,'name trades wins losses win_pct success net nov dec mtm_dd worst_day worst_trade recovery required')}

{table(focus,'name half lag1 lag2 both onepct floor stress_dd ex_day ex_three')}

Half is 0.50% adverse per side. Lag columns add minutes to entry and exit at 0.25%. Both uses 0.50% plus one minute. Floor and stress_dd summarize these cases, normal and 1%. The independent 54-cell grid uses every pair of entry and exit delays 0, 1 or 2 with six rates. See stress_extremes.csv for the wider range. Required is historical path funding, not a recommendation.

## What happened on the 11 losing trades?

{table(x,'key side exit net mfe_pct mae_pct pnl5 pivot_reversal signal_breach reentry primary')}

The 11 losers cost 62,472.44. All exited by SuperTrend. None reached +25%, the 50% D gate or same-day expiry. Zero-slippage replays still lost on every one. There was no extra entry delay in the primary run. Five recrossed their pivot, seven breached the signal candle and four fell more than 10% within ten minutes. This measures option price decline. OHLC data cannot isolate time decay from changes in spot or implied volatility.

* A accounts for 36,364.94 across four trades. Each had negative estimated liquidation at five minutes and never reached +5%. November 19 NIFTY lost 12,622.78 in 20 minutes. December 2 SENSEX was a re-entry following a Rule D win. On December 14 both put positions reversed together and lost 15,522.50.
* B accounts for 26,107.50 across seven trades that first reached at least +5%. The November 16 and 17 pairs moved 15–22% favourably before reversing. November 18 SENSEX crossed back through the pivot. November 25 NIFTY surrendered a 21.5% excursion. December 17 NIFTY reversed after 15.7%. These are descriptions of price paths, not identified market causes.
* All eleven had a positive hypothetical liquidation mark at a first-five-minute high. Only six were positive at minute one and two at minute five. Eight had at least one profitable earlier sampled opening. These are hindsight opportunities. A fixed exit at the best point is infeasible. The holding_checkpoints.csv flag distinguishes observations after exit from those in the holding period. Highs and lows exclude the exit candle after its open.
* Nine overlapping losers lost 42,431.09. The 21 overlapping winners earned 250,927.36. Overlap attributes a whole trade whenever intervals intersect. It is not an estimate of the effect of removing a second trade. The primary labels are disjoint. Secondary flags C through I in the study definitions cover overlap, repeat, volatility, stagnation, expiry, execution and residual evidence. A/B take priority, so these secondary descriptions add no further loss to the total.

### Winner comparison and regime diagnostics

All 22 winners also reached +5%. Twenty were hypothetically profitable in the first five minutes. Signal-candle breaches occurred in seven winners as well as seven losses. Pivot recross occurred in seven winners versus five losses. Ten winning candles and four losing candles exceeded 1.5 ATR. A decline beyond 10% in ten minutes occurred in two winners and four losses. A favourable first high or a large body cannot safely classify a trade on its own. No indicator was added to entries.

{table(read('market_regime_analysis').query("feature in ['adx','natr','width_pct','pivot_atr','range_atr','relvol','sideways','weak_break','low_vol','high_vol','opening_reversal','late']"),'winner feature count mean median')}

These are exploratory summaries. Sideways denotes ADX below 20. Weak means signed pivot distance below 0.5 ATR. Low and high volatility use ATR divided by its 20-bar mean below 0.8 or above 1.2. Opening reversal is a 09:xx signal followed by pivot recross. Late means 13:00 onwards. Relative volume uses the previous completed option minute versus ten earlier contiguous minutes where present. The opening range uses the first five minutes. Gaps and pivots refer to the prior complete archived session for each source group. Some dates are far apart, including November 5 to 16.

## Why the 41,838.31 drawdown occurred

The highest open mark before this trough was 312,190.86 at **November 16 09:59** on 300,000 starting cash. At **November 19 12:09** equity was 270,352.55. It recovered on **November 20 14:00**, spanning five observed sessions and 1,741 session-minute intervals. Peak simultaneous debit during the episode was 67,097.18.

{table(d,'key overlap reentry peak_mark trough_mark contribution net')}

The change in realized P&L accounted for 25,936.08. Open P&L fell by 15,902.23, from positive 12,190.86 to negative 3,711.37. The first correlated call pair contributed 20,297.03 including lost unrealized gains. The later November 19 NIFTY put lost 12,622.78. Its noon re-entry was down 3,711.37 at the trough but closed up 13,502.68. The episode therefore combines profit surrender, consecutive realized losses and temporary adverse movement. It cannot be explained by the worst day alone.

{table(read('drawdown_by_group'),'dimension value amount')}

Rows within each dimension sum to 41,838.31. Do not sum dimensions together. The overlapping-trade grouping includes a position that overlaps later in its lifetime. The exact path and contribution timestamps are in drawdown_reconstruction.csv and drawdown_contributors.csv. H2, D50_3 and P6 had identical marks at this peak and trough. Their changed D thresholds and SENSEX expiry rules did not change the contributing positions up to that point.

## Correlation and repeat trades

C11 earned 190,754.47 versus H2's 191,141.47. It saved 7,717.71 on baseline losing days and gave up 8,104.71 on profitable days. It retained 19 of 22 original winners unchanged. Drawdown improved by 4,638.02 and the worst day improved by 6,546.73. The largest individual loss remained 12,622.78. A later recovery masked it in the daily figure.

{table(changed,'session H2 C11')}

On December 14 C11 skipped the simultaneous SENSEX loss of 8,094.10. On November 16 a later SENSEX entry actually made the outcome worse. The initial preregistration treats no post-entry mark as insufficient evidence to accept a correlated addition. An **unranked post-selection sensitivity** allowing simultaneous ties earned 190,069 but restored the entire 41,838.31 drawdown and 15,522.50 worst day. The C11 benefit is sensitive to sequencing. It is not evidence that screening already-losing positions alone solves the problem.

{table(read('correlated_exposure_results'),'name trades net mtm_dd worst_day required both unchanged_winners')}

C1 is unrestricted, C2 one open, C3 blocks same-direction overlap, C4 halves a correlated second entry, C5 uses one lot per index, C6 once per index, C7 one daily, C8 two daily, C9 NIFTY, C10 SENSEX, C11 a nonnegative marked first position, C12 a D-armed first position. C13 chooses signed pivot distance divided by ATR at simultaneous signals. TieN and TieS use fixed priority. No eligible synchronized order books were found for executable-liquidity tie-breaking.

Three same-index repeat trades netted 11,318.18. The November 19 reversal exit was followed by +13,502.68. After D exits, December 2 lost 8,219.66 and December 16 gained 6,035.16. Removing all repeats lost 11,318.18. Removing repeats after a loss alone cost the largest recovery. Normal-path duplicates are in path_equivalents.csv.

{table(read('reentry_analysis'),'name trades net mtm_dd repeat_net half lag1 lag2 both')}

R1 original, R2 block after loss, R3 maximum one repeat, R4–R6 five, ten or fifteen minutes after loss, R7 fresh close beyond both boundaries, R8 new confirmed swing breakout, R9 block same direction following failed losing breakout, R10 halt entries after two consecutive realized losses. The screen includes the prior variant with no further signal per index. Chronological re-entry effects can offset a positive frozen-exit comparison.

## Exit studies

{table(read('breakout_failure_results'),'name net mtm_dd losses_prevented premature retained_winners worst_trade both')}

E1 returns inside the band, E2 recrosses the pivot, E3 breaks the signal extreme, E4 moves to the wrong side of RSI 50, E5 has two adverse bodies, E6 combines failed band or pivot with adverse RSI versus entry. A suffix gives consecutive confirmations. Completed five-minute windows only count full post-entry bars. A two-bar E3 test requires both bars to breach. Immediate E1 produced the lowest new-rule drawdown, 15,567.10, but only 50,744.90 net and negative combined stress. Pivot or signal exits reduced the largest loss but worsened drawdown.

M5_down10 kept all 22 winning trades unchanged and led combined stress at 179,776.73, but 0.50% alone produced 158,631.09 and the original drawdown persisted. The swing stop and F0111 also kept all 22 unchanged. Results include 25 independent checkpoints. Weak means no high above entry plus RSI deterioration. Checkpoint conditions are evaluated once at the elapsed time using completed closes.

{table(read('atr_stop_results'),'name net mtm_dd avg_loss worst_trade premature big_missed both')}

Fixed premium stops use the original entry debit price, ATR stops freeze at the signal. Underlying ATR and signal invalidation use completed spot extremes followed by actual option opens. Swing levels require two bars on both sides. The 2 ATR underlying stop preserved more net than the fixed stops but left 40,116 drawdown. Option ATR7 and ATR14 lacked prior contiguous history on nine and twenty signals. Eligible-only controls isolate their effect.

{table(matched,'name eligible incremental_net dd_change')}

Each option ATR stop underperformed its matched entry-availability control. Profit locks L1–L9 follow the requested activation and floor sequence with entry-price breakeven for L1. Progressive A uses cost-adjusted breakeven. All retain prior floors once D is armed. Completed highs can only raise protection for subsequent bars. Gaps use the open and touches use the next eligible opening. No guaranteed price. Each progressive system lowered net. Earlier locks changed repeat contributions and generally worsened stressed profit.

{table(read('profit_protection_results'),'name net mtm_dd activations lock_exits repeat_net lag1 both')}

Daily halts include prior completed close liquidation at adverse tick prices and fees. A breach halts new orders and exits remaining positions at the next eligible opening. Actual overshoots and daily peaks are in daily_halts.csv. Peak20000_25 led new-rule normal net at 196,203.86 but left the same drawdown and worst day. It cannot protect before reaching the daily gate.

{table(read('portfolio_risk_results'),'name net mtm_dd worst_day sacrificed_winning_days saved_losing_days both')}

## Named combinations

{table(combos,'name trades wins net mtm_dd worst_day recovery both score')}

A pivot, B signal candle, C +20/10 lock, D progressive B, E 20% fixed, F daily 10,000, G no same direction, H reduced second sizing, I once per index, J fresh breakout, K C+F, L B+H, M progressive B plus no repeat after loss, N spot 1.5 ATR plus H, O one daily and P one lot each. Q pairs M5_pivot with C11, the standalone leaders in the prespecified component pools. It is exploratory. Its 162,409.76 and 18,855.72 worst loss miss the mandate. H2-I is the strongest materially changed named combination under the retention screen. C11 won overall among new H2 rules under that screen. C10 led raw recovery among H2 modifications at 7.51. T8 led overall at 7.58 with the lowest historical cash requirement of 34,614.14. C10 required 39,893.57. F0111 led overall net, retained all winners and had the lowest drawdown among controls retaining 90% net. It still missed the drawdown and largest-day criteria.

## Capital and target frequency

{table(capital[(capital.cash.isin([50000,100000]))&capital.name.isin(['H2','C11','C10','T10','T8','F0111','Spot14x2'])],'name cash filled rejected net mtm_dd dd_pct worst_day')}

Spot14x2 led the 50,000 constrained sample after 22 cash rejections. Its 24,112 drawdown was 48.22% of starting cash. Net fell to 152,247 under combined funded stress. This is path dependence, not the full-path 90% target. C10 led among fully fundable paths at 50,000. F0111 led at 100,000, with 30.42% drawdown. Where starting cash fully covers every historical debit, the verified chronological path is reused. Below that requirement the simulation rejects unaffordable orders and continues. Rejected signals can be more numerous than completed trades. No quantity is cut except in designated sizing variants.

At 300,000 starting capital H2 used 69,948.44 maximum concurrent debit but needed 92,886.71 to fund the same sequence after losses. C11 required 93,263.13. Worst grid funding reached 103,002.49 and 101,027.05 respectively. An illustrative 10% MTM and 5% day-loss budget scales the stressed paths to 504,273.70 and 452,122.50. Those are exposure illustrations without a guarantee or funding recommendation.

{table(focus,'name active avg_active avg_session gain2000 gain3000 gain5000 gain10000 loss5000 loss10000')}

These are inclusive counts. See daily_target_analysis.csv for active and all-session percentages. H2-O is C7. T10 retained higher profit and lower drawdown with the same one-trade two-lot mandate. H2-P allows repeated trades and caps concurrency only. C11 surpassed P6-R net but carried materially higher drawdown. No unqualified improvement across equal mandates was demonstrated.

## Robustness and limitations

{table(sim[(sim.block==3)&sim.name.isin(focus.name)],'name median p05 dd95 dd99 p_loss p_dd_20000 p_dd_40000')}

The bootstrap resampled 26 daily portfolio returns at fixed quantity in paired circular blocks of one, three and five sessions. Each length has 10,000 paths per rule, retaining both index results within each session. Probabilities are fractions. Daily closing drawdown understates intraday excursions. C11 minus H2 had a three-session block 95% range of −18,542 to +21,170. C7 minus T10 ranged from −25,755 to +19,722. Leave-one-out and winner removals subtract observed contributions, without reoptimizing. Top-three profit share is a fraction. The parameter stability file compares adjacent predefined values, not an optimized frontier.

The 26 observations include December 9 with 113 minutes per index and no H2 trade. Missing calendar dates are absent, not imputed as idle sessions. The 524 missing index-minute records appear in missing_data.csv. Only 16 H2 sessions had entries. All results reuse November–December development data. The 117 distinct parameter sets include controls and eligibility diagnostics, plus 17 alias labels. Multiple testing, use of the same dates in earlier studies, exposure changes, sparse loss observations and selection of Q limit inference. Post-selection diagnostics are separate. No untouched, complete, comparable option archive was identified.

### Prior work and audit

Phase 5 established D and showed how additional entries affected stop comparisons. Phase 6 found the early lock and SENSEX exclusion promising at zero delay. Phase 6.5 showed membership changes dominated the delayed P6-R shortfall. Previous tests included fixed stops, partial sizing, daily limits, ATR trails and D hybrids. Exact Phase 6.5 scenarios were used as benchmark references. All 42 benchmark cases and individual normal fills reconciled. The H2 fixed and daily overlays in prior_control_checks.csv also match. Newly computed diagnostics require underlying paths. The registry distinguishes {counts['new full H2 configuration']} new full definitions including eligibility controls, {counts['prior with additional diagnostics']} earlier settings and {counts['alias']} aliases. Original documents and source hashes are inventoried.

Five-minute completed spot bars drive SuperTrend(10,3), Wilder RSI(14) above 55 or below 45, Bollinger(20,2) and prior complete R1/S1. Entries 09:20 inclusive to 14:45 exclusive use the nearest expiry and previous completed option quote closest to 1% of spot. H2 excludes SENSEX 0 DTE. Rule D requires 50% high appreciation, three completed lower highs and a lower close than three minutes earlier at an aligned five-minute boundary. The first valid decision precedes any delay. SuperTrend reversal and 15:20 liquidation remain. No same-index re-entry at exit. Quantities use the inherited 65 and 20 unit lot mappings. Tick and instrument-family fallbacks require external verification. All times IST. Primary execution uses adverse tick rounding, separate modeled fees, 0.25% each side and prior completed volume at least quantity. Raw historical prints cannot verify fills. No synchronized trade-day quotes or invented intraminute paths were used. The archive does not establish order-book depth or seconds-level latency.

## Charts

{charts}
"""
    (out/'KINGMAKER_PHASE6_6_FINAL_REPORT.md').write_text(report,encoding='utf8')
def main():
    register()
    prepare(f.k.prepare())
    reconcile()
    forensics()
    study=assess()
    stress(study)
    draws=stability(study)
    supplemental(study)
    charts(study,draws)
    audit(study)
    testing()
    report(study)
    print('Complete',out)
if __name__=='__main__':main()
