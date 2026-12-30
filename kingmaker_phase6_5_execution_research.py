"""Offline execution research. Run with .venv/Scripts/python.exe -B kingmaker_phase6_5_execution_research.py."""
import json, math, hashlib, itertools, re, sys, io, unittest
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import kingmaker_phase6_risk_research as g
p,f,v,M=g.p,g.f,g.v,g.M
prior=p.DATA/'kingmaker_phase6_20261226_204445_589297'
out=p.DATA/f.localnow().strftime('kingmaker_phase6_5_%Y%m%d_%H%M%S_%f')
rate=.0025
rates=[0,.001,rate,.0035,.005,.0075,.01,.015]
steps={'A':[(15,'cost'),(25,5),(40,15),(60,30),(100,50)],
       'B':[(15,5),(25,10),(40,20),(60,35),(100,60)],
       'C':[(15,10),(25,15),(40,25),(60,40),(100,70)],
       'D':[(20,5),(30,15),(50,25),(75,40),(100,60)]}
X={'exclude':True}
L={'arm':15,'lock':10}
R=X|L
D={'pct':50,'n':3}
C={'cap':1}
bench={'P6':{},'P6-R':R,'D50_3':D,'BE15_10':L,'P6-O':C,'P6-P':C|{'pct':25}}
locks=[(15,10),(15,5),(15,7.5),(20,5),(20,10),(20,15),(25,10),(25,15),(30,15),(30,20),(35,20),(40,25),(15,'cost'),(20,'cost')]
def definitions():
    a=dict(bench)
    a.update({'R'+str(i):X|dict(arm=t,lock=k) for i,(t,k) in zip([*range(1,13),14,15],locks)})
    a['R13']=X
    a.update({'System'+k:X|dict(system=k) for k in steps})
    for t,m in itertools.product([5,7,14],[1,1.5,2]):
        a[f'ATR{t}x{m}']=X|dict(vol='atr',period=t,mult=m)
    for name in ['sigma','trailing','hybrid']:a[name]=X|dict(vol=name)
    for i,c in enumerate([{},X,L,dict(arm=20,lock=10),dict(arm=25,lock=15),*[dict(system=k) for k in steps]],1):
        a['H'+str(i)]=D|c
        if i>=3:a[f'H{i}X']=D|c|X
    for t,n in [(40,3),(40,5),(45,3),(45,5),(50,3),(50,5),(55,3)]:
        a[f'D{t}_{n}']={k:x for k,x in dict(pct=t,n=n).items() if x!={'pct':40,'n':5}[k]}
    for i,c in enumerate([R,R|dict(single=True),R|C,R|dict(cap=2),R|dict(lots=1),R|C,R|dict(index='NIFTY'),R|dict(index='SENSEX'),D|C],1):
        a[f'T{i}']=c
    for x in [1,2,3,5]:a[f'deviation{x}']=R|dict(dev=x)
    for x in [1,2]:a[f'cancel{x}']=R|dict(age=x)
    a['volume10']=R|dict(liquid=True)
    for l,x,d,e in itertools.product([0,1],repeat=4):
        a[f'F{l}{x}{d}{e}']=(L if l else {})|(X if x else {})|(D if d else {})|({'liquid':True,'dev':3,'age':2} if e else {})
    return a

def save(file,records):
    pd.DataFrame(records).to_csv(out/(file+'.csv'),index=False,float_format='%.8f')
def read(file):return pd.read_csv(out/(file+'.csv'))
def register():
    out.mkdir()
    plan=dict(frozen=str(f.localnow()),source=str(prior),definitions=definitions(),steps=steps,
        t10='Best minimum net over normal, 50bp, delays 1 and 2 and 50bp+1 for H3-H5 with or without X, then cap one',
        tie='NIFTY first then SENSEX. Ordered by signal, one filled trade counts against daily cap.',
        primary='Adverse tick fills, strict 15:20, prior completed volume >= quantity. Legacy separately.',
        vol='15% gate. SMA true range, 2 sigma of 7 one minute log returns times peak, 10% trail, hybrid max(8% peak,1.5 ATR7).',
        screening='Min retention over 50bp,100bp,1m,2m,50bp+1m. Robust choice maximizes minimum net across these plus normal subject to both months positive, recovery >=3 and no day below -20000. Prefer simpler within 1% of maximum floor. Restricted choice highest minimum net among cap=1. Ties alphabetical.',
        shortlist='Six benchmarks, T2/3/9/10, robust, restricted, highest normal, recovery, floor, best progressive, best hybrid and best volatility',
        rates=rates,delays=[0,1,2,3],asymmetric=[[.0025,x] for x in [.005,.0075,.01]]+[[.005,.0075],[.005,.01]],
        blocks=[1,3,5],simulations=10000,seed=650026,targets=[165000,75,25000,10000,6,.9,.85,.8],
        risk=dict(fixed=[15,20,25],daily=[5000,7500,10000,12500]),capital=300000,
        ambiguity='defer new stop until next bar vs exit next open on ambiguous touch',
        improved='last completed volume >=10x order quantity, 3% absolute opening deviation, cancel over 2 minutes',
        neighbor='mean minimum normal net of grid cell and its adjacent available Rule D neighbours sharing one parameter, tie simpler',
        original_hashes=g.hashes())
    path=out/'research_configuration.json'
    path.write_text(json.dumps(plan,indent=2),encoding='utf8')
    (out/'preregistration.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    print(out,flush=True)

def prepare(data):
    g.out=out
    g.setup(data)
    for a in p.pool:
        a.last=a.start+len(a.open)-1
        a.st=a.b if a.start+a.b<365 else None
        for h in range(3):
            t=a.times[-1]+M
            if t not in a.candles:break
            g.extend(a,len(a.times))
        a.volprev=[float(a.candles.get(a.t+(k-1)*M,{}).get('volume') or 0) for k in range(4)]
        tr=np.maximum(a.high-a.low,np.maximum(abs(a.high-np.r_[a.quote,a.close[:-1]]),abs(a.low-np.r_[a.quote,a.close[:-1]])))
        a.tr={n:pd.Series(tr).rolling(n).mean().to_numpy() for n in [5,7,14]}
        a.sig=pd.Series(np.diff(np.log(np.r_[a.quote,a.close]))).rolling(7).std().to_numpy()
    print(len(p.pool),'signals',flush=True)

def price(x,r,buy,tick,legacy=False):
    if not g.valid(x):raise ValueError('Missing executable print')
    if legacy:return v.p._slippage_price(float(x),r,is_buy=buy)
    units=x*(1+r if buy else 1-r)/tick
    return round((math.ceil(units-1e-8) if buy else math.floor(units+1e-8))*tick,6)

def floor_at(a,z,c,h,peak):
    b=z['buy']
    if 'vol' in c:
        if peak<1.15*b:return 0
        kind=c['vol']
        atr=a.tr[c.get('period',7)][h]
        dist={'atr':atr*c.get('mult',1.5),'sigma':2*a.sig[h]*peak,'trailing':.1*peak,'hybrid':max(.08*peak,1.5*atr)}[kind]
        return g.up(peak-dist,a.tick) if np.isfinite(dist) else 0
    levels=steps[c['system']] if 'system' in c else [(c['arm'],c['lock'])]
    return max([0]+[z['be'] if k=='cost' else g.up(b*(1+k/100),a.tick) for t,k in levels if peak>=b*(1+t/100)-1e-9])

def close(z,a,j,why,legacy):
    if j>=len(a.open):raise ValueError(('missing exit',a.key,j))
    raw=float(a.open[j])
    sell=price(raw,z['rate'],False,a.tick,legacy)
    q=z['quantity']
    cost=g.fee(a.idx,sell,q,False)
    z.update(exit=a.times[j],finish=a.start+j,j=j,sell=sell,raw=raw,exitfee=cost,reason=why,minutes=j-z['i'],
        volume_flag=min(a.volume[z['i']],a.volume[j])<q,net=round((sell-z['buy'])*q-z['entryfee']-cost,2))
    for key in ['d_activation','lock_activation','trigger']:
        if z.get(key) and z[key]>z['exit']:z[key]=None
    if why=='daily':z.update(trigger=None,stop=0)

def order(a,c,i,delay,br,sr,legacy,only,ambiguous):
    q=a.q//2*c.get('lots',2)
    b=price(a.open[i],br,True,a.tick,legacy)
    z=dict(key=a.key,signal=a.t,index=a.idx,side=a.side,day=a.day,symbol=a.sym,expiry=a.expiry,strike=a.strike,
        dte=(datetime.fromisoformat(a.expiry[:10]).date()-a.e.date()).days,quantity=q,lots=c.get('lots',2),i=i,start=a.start+i,
        entry=a.times[i],buy=b,cost=b*q,rate=sr,entry_rate=br,tick=a.tick,entryfee=g.fee(a.idx,b,q,True),
        stop=0,lock_activation=None,trigger=None,ambiguous=0,prior_volume=a.volprev[i],supertrend=a.times[a.st] if a.st else None)
    z['be']=g.breakeven(z)
    act,d=f.rule_times(a,b,i,c.get('pct',40),c.get('n',5))
    z['d_activation']=a.times[act] if act is not None else None
    end=d if d is not None else a.b
    why='D' if d is not None else 'SuperTrend' if a.st else 'squareoff'
    lock=peak=0
    fixed=g.up(b*(1-c['fixed']/100),a.tick) if 'fixed' in c else 0
    protect=any(k in c for k in ['arm','system','vol'])
    if fixed or protect:
        for h in range(i,end):
            stop=max(lock,fixed)
            if stop and a.low[h]<=stop:
                end=h if h>i and a.open[h]<=stop else h+1
                why='lock' if lock>=fixed else 'fixed'
                z.update(trigger=a.times[end],stop=stop)
                break
            if not protect:continue
            if peak>=a.high[h] and 'vol' not in c:continue
            peak=max(peak,a.high[h])
            new=max(lock,floor_at(a,z,c,h,peak))
            if new>lock:
                if not lock:z['lock_activation']=a.times[h+1]
                if a.low[h]<=new:
                    z['ambiguous']+=1
                    if ambiguous:
                        end=h+1
                        why='lock'
                        z.update(trigger=a.times[end],stop=new)
                        break
                lock=new
    z['decision']=a.times[end]
    hit=end+(delay if not only or why==only else 0)
    if not legacy:hit=min(hit,365-a.start)
    close(z,a,hit,why,legacy)
    return z

def replay(c,entry=0,delay=0,br=rate,sr=None,legacy=False,only='',ambiguous=False,cash=300000,bypass=False):
    sr=br if sr is None else sr
    rows=[];breaches=[];skips=defaultdict(int)
    for day in p.days:
        live={};pending={};count=0;real=0;halt=False;seen=set()
        for m in range(369 if legacy else 366):
            gone=set()
            if 'limit' in c and live and not halt:
                mark=real
                for z in live.values():
                    a=p.lookup[z['key']]
                    sell=price(a.close[m-a.start-1],sr,False,a.tick,legacy)
                    mark+=(sell-z['buy'])*z['quantity']-z['entryfee']-g.fee(a.idx,sell,z['quantity'],False)
                if mark<=-c['limit']:
                    halt=True
                    pending.clear()
                    for z in live.values():
                        a=p.lookup[z['key']]
                        if min(365,m+delay)<z['finish']:
                            z['decision']=p.starts[day]+M*m
                            close(z,a,min(365,m+delay)-a.start,'daily',legacy)
                    breaches.append(dict(day=day,time=p.starts[day]+m*M,mark=mark))
            for idx,z in list(live.items()):
                if z['finish']==m:
                    cash+=z['cost']+z['entryfee']+z['net']
                    real+=z['net']
                    gone.add(idx)
                    del live[idx]
            if 'limit' in c and not halt and not live and real<=-c['limit']:
                halt=True;pending.clear()
                breaches.append(dict(day=day,time=p.starts[day]+m*M,mark=real))
            if halt:continue
            for a in p.signals[day,m]:
                if a.idx in gone or a.idx in live or a.idx in pending or (c.get('once') and a.idx in seen):continue
                if c.get('index',a.idx)!=a.idx or (c.get('exclude') and a.idx=='SENSEX' and a.expiry[:10]==day):continue
                if c.get('single') and (live or pending):continue
                if count+len(pending)>=c.get('cap',999):continue
                pending[a.idx]=a
            for idx,a in list(pending.items()):
                if m!=a.start+entry:continue
                del pending[idx]
                if entry>c.get('age',99):skips['age']+=1;continue
                if abs(a.open[entry]/a.quote-1)*100>c.get('dev',math.inf):skips['deviation']+=1;continue
                if not legacy and not bypass and a.volprev[entry]<a.q/2*c.get('lots',2)*(10 if c.get('liquid') else 1):
                    skips['volume']+=1;continue
                z=order(a,c,entry,delay,br,sr,legacy,only,ambiguous)
                debit=z['cost']+z['entryfee']
                if cash<debit:skips['cash']+=1;continue
                cash-=debit;count+=1;seen.add(a.idx)
                live[idx]=z;rows.append(z)
            assert cash>=-1e-6
        assert not live and not pending
        if halt:breaches[-1].update(actual=real,overshoot=max(0,-real-c['limit']))
    return rows,breaches,skips

def measured(name,rows):
    g.enrich(rows)
    m=g.metrics(name,rows)
    x=np.array(sorted([z['net'] for z in rows],reverse=True))
    y=g.daily(rows)
    streak=lambda values:max([0]+[len(list(group)) for neg,group in itertools.groupby(values,lambda x:x<0) if neg])
    m['consecutive_trade_losses']=streak([z['net'] for z in sorted(rows,key=lambda z:z['exit'])])
    m['consecutive_day_losses']=streak(y)
    l=[z for z in rows if z['reason']=='lock']
    for z in rows:
        a=p.lookup[z['key']]
        z.update(intended=z['stop'] or a.open[z['j']],volume_in=a.volume[z['i']],volume_out=a.volume[z['j']],
            premium_vol_pct=100*np.std(np.diff(np.log(np.r_[z['entry_raw'],a.close[z['i']:z['j']]]))) if z['minutes'] else 0)
        z['shortfall']=(z['intended']-z['sell'])*z['quantity']
        z['intended_net']=z['net']+z['shortfall']+z['exitfee']-g.fee(a.idx,z['intended'],z['quantity'],False)
    m.update(median_trade=np.median(x) if len(x) else 0,avg_win=g.avg(x[x>0]),top3_share=g.ratio(sum(x[:3]),m['net']),
        ex_three=m['net']-sum(x[:3]),ex_day=m['net']-max(y),ex_two_days=m['net']-sum(sorted(y)[-2:]),
        activations=sum(bool(z['lock_activation']) for z in rows),lock_exits=len(l),successful=sum(z['sell']>=z['stop'] for z in l),
        failed=sum(z['sell']<z['stop'] for z in l),lock_losses=sum(z['net']<=0 for z in l),activated_net=sum(z['net'] for z in rows if z['lock_activation']),
        locked_target=sum(z['intended_net'] for z in l),lock_net=sum(z['net'] for z in l),shortfall=sum(z['shortfall'] for z in l),
        ambiguous=sum(z['ambiguous'] for z in rows))
    for t in [2000,3000,5000,-5000,-10000]:
        k=('gain' if t>0 else 'loss')+str(abs(t))
        m[k]=int(sum(y>=t if t>0 else y<t))
        m[k+'_all']=100*m[k]/len(y)
        m[k+'_active']=100*g.ratio(m[k],m['active'])
    return m

def reconcile():
    old=pd.read_csv(prior/'all_trades.csv')
    daily=pd.read_csv(prior/'daily_pnl_comparison.csv')
    ref=pd.read_csv(prior/'execution_delay_results.csv')
    slip=pd.read_csv(prior/'slippage_sensitivity.csv')
    checks=[];trades=[]
    for n,c in bench.items():
        for lag,r in [(0,rate),(1,rate),(2,rate)]+[(0,x) for x in [0,.001,.005,.0075,.01]]:
            rows=replay(c,lag,lag,r,legacy=True)[0]
            m=measured(n,rows)
            base=(ref[(ref.name==n)&(ref.delay==lag)] if r==rate else slip[(slip.name==n)&(slip.rate==r)]).iloc[0]
            checks.append(dict(name=n,delay=lag,rate=r,net=m['net'],dd=m['mtm_dd'],net_diff=m['net']-base.net,
                dd_diff=m['mtm_dd']-base.mtm_dd,count_diff=len(rows)-base.trades))
            if lag or r!=rate:continue
            target=old[old.name==n].set_index('key')
            assert len(target)==len(rows) and np.allclose(g.daily(rows),daily[daily.name==n].net,atol=.001,rtol=0)
            for z in rows:
                prev=target.loc[z['key']]
                diff=[]
                for field in 'signal entry exit symbol expiry quantity buy sell raw entryfee exitfee slippage net reason d_activation'.split():
                    a,b=z[field],prev[field]
                    if pd.isna(a) and pd.isna(b):continue
                    if isinstance(a,(int,float,np.number)):
                        if abs(a-b)>1e-5:diff.append(field)
                    elif str(a)!=str(b):diff.append(field)
                source=p.lookup[z['key']]
                arm=next((source.times[i+1] for i in range(z['j']) if 'arm' in c and source.high[i]>=1.15*z['buy']-1e-9),None)
                trades.append(dict(name=n,key=z['key'],difference=' '.join(diff),reconstructed_arm=arm,observed_arm=z['lock_activation'],
                    stop_match=bool((pd.isna(prev.stop) and not z['stop']) or abs(prev.stop-z['stop'])<1e-5)))
    save('baseline_reconciliation',checks);save('fill_reconciliation',trades)
    assert all(abs(x['net_diff'])<.01 and abs(x['dd_diff'])<.01 and not x['count_diff'] for x in checks)
    assert all(not x['difference'] and x['stop_match'] for x in trades)
    print('Matched',len(trades),len(checks),flush=True)

def diff(a,b):
    x={z['key']:z for z in a};y={z['key']:z for z in b}
    common=x.keys()&y.keys()
    add=y.keys()-x.keys();miss=x.keys()-y.keys()
    return dict(matched=len(common),matched_delta=sum(y[k]['net']-x[k]['net'] for k in common),
        added=len(add),removed=len(miss),additional_net=sum(y[k]['net'] for k in add),removed_net=sum(x[k]['net'] for k in miss),
        reentry_losses=sum(min(0,y[k]['net']) for k in add if any(z['index']==y[k]['index'] and z['day']==y[k]['day'] and z['entry']<y[k]['entry'] for z in b)),
        flipped=sum(x[k]['net']>0>y[k]['net'] for k in common),prevented=sum(x[k]['net']<0<=y[k]['net'] for k in common),
        premature=sum(x[k]['net']>0 and y[k]['exit']<x[k]['exit'] for k in common),
        expiry_delta=sum(z['dte']==0 for z in b)-sum(z['dte']==0 for z in a),
        overlap_delta=sum(z['simultaneous'] for z in b)-sum(z['simultaneous'] for z in a))

def latency():
    matrix=[];reason=[];detail=[];top=[];frozen=[]
    base=replay(R,legacy=True)[0]
    measured('normal',base)
    save('p6r_trade_forensics',base)
    for name,c in bench.items():
        normal=replay(c,legacy=True)[0];measured(name,normal)
        for i,j in itertools.product(range(4),repeat=2):
            rows=replay(c,i,j,legacy=True)[0]
            matrix.append(dict(entry_delay=i,exit_delay=j,**measured(name,rows),**diff(normal,rows)))
    for why in ['lock','D','SuperTrend','fixed','squareoff']:
        for lag in range(4):
            c=R if why!='fixed' else R|dict(fixed=15)
            rows=replay(c,0,lag,legacy=True,only=why)[0]
            reason.append(dict(exit_type=why,lag=lag,**measured('P6-R' if why!='fixed' else 'R+15stop',rows)))
    for i,j,r in [(0,0,rate),(1,0,rate),(0,1,rate),(1,1,rate),(2,2,rate),(0,0,.005),(0,0,.0075),(0,0,.01)]:
        rows=replay(R,i,j,r,legacy=True)[0]
        measured('',rows)
        a={z['key']:z for z in base};b={z['key']:z for z in rows}
        for key in sorted(a.keys()|b.keys()):
            old=a.get(key,{});new=b.get(key,{})
            loss=old.get('net',0)-new.get('net',0)
            rec=dict(key=key,entry_lag=i,exit_lag=j,rate_scenario=r,status='added' if not old else 'removed' if not new else 'matched',
                base_net=old.get('net',0),base_reason=old.get('reason'),loss=loss,winner_to_loss=old.get('net',0)>0>new.get('net',0),
                missed_move=(new.get('buy',0)-old.get('buy',0))*old.get('quantity',0) if new and old else None,
                exit_change=(old.get('sell',0)-new.get('sell',0))*old.get('quantity',0) if new and old else None)|new
            detail.append(rec)
            if i==j==1:top.append(rec)
            if old:
                w=order(p.lookup[key],R,i,j,r,r,True,'',False)
                frozen.append(dict(key=key,i=i,j=j,rate=r,net=w['net'],loss=old['net']-w['net'],eligible=bool(new)))
    save('frozen_entry_diagnostics',frozen)
    save('top_degradation',sorted(top,key=lambda z:-z['loss'])[:10])
    save('profit_lock_failure_analysis',detail)
    save('combined_latency_matrix',matrix)
    save('entry_latency_analysis',[m for m in matrix if m['exit_delay']==0])
    save('exit_latency_analysis',[m for m in matrix if m['entry_delay']==0])
    save('exit_reason_degradation',reason)
    slip=[]
    for r in [.005,.0075,.01]:
        y=replay(R,br=r,legacy=True)[0]
        slip.append(dict(scenario=r,**measured('P6-R',y),**diff(base,y)))
    save('slippage_attribution',slip)

def evaluate():
    configs=definitions()
    results={};runs={};other=[];cache={};aliases={};fac=[]
    no_lock=g.enrich(replay(X)[0])
    def screen(n,c):
        key=json.dumps(c,sort_keys=True)
        if key in cache:
            canon=cache[key];aliases[n]=canon
            results[n]=dict(results[canon],name=n,alias=canon)
            runs[n]=runs[canon]
            return
        cache[key]=n
        ms=[]
        for scenario,r,k in [('normal',rate,0),('half',.005,0),('onepct',.01,0),('delay1',rate,1),('delay2',rate,2),('both',.005,1)]:
            rows,_,reject=replay(c,k,k,r)
            m=measured(n,rows)
            if not ms:
                runs[n]=rows
                m.update(diff(no_lock,rows))
            ms.append(m)
            other.append(dict(scenario=scenario,volume_reject=reject['volume'],dev_reject=reject['deviation'],stale=reject['age'],**m))
        t=ms[0]
        for label,b in zip(['half','onepct','delay1','delay2','both'],ms[1:]):
            t[label]=b['net'];t[label+'_dd']=b['mtm_dd']
        t.update(floor=min(b['net'] for b in ms),worst_dd=max(b['mtm_dd'] for b in ms),sensitivity=abs(t['half']-t['net']),
            robustness=min(b['net']/t['net'] for b in ms[1:]) if t['net']>0 else 0,alias=n,complexity=len(c))
        results[n]=t
    for n,c in configs.items():screen(n,c)
    parent=max(sorted(['H3','H4','H5','H3X','H4X','H5X']),key=lambda n:min(results[n][k] for k in ['net','half','delay1','delay2','both']))
    configs['T10']=configs[parent]|C
    screen('T10',configs['T10'])
    allm=pd.DataFrame(results.values())
    unique=allm[allm.name==allm.alias].copy()
    def pick(names):
        return sorted(names,key=lambda n:(-results[n]['floor'],n))[0]
    restricted=pick([n for n,c in configs.items() if c.get('cap')==1])
    eligible=[n for n,c in configs.items() if results[n]['recovery']>=3 and results[n]['worst_day']>=-20000 and min(results[n]['nov'],results[n]['dec'])>0 and not n.startswith('T')]
    cutoff=.99*results[pick(eligible)]['floor']
    winner=min([n for n in eligible if results[n]['floor']>=cutoff],key=lambda n:(len(configs[n]),n))
    canon=lambda n:aliases.get(n,n)
    short=list(dict.fromkeys(map(canon,[*bench,'T2','T3','T9','T10',winner,restricted,*[unique.nlargest(1,k).name.iloc[0] for k in ['net','recovery','floor']],
        pick([n for n in configs if n.startswith('System')]),pick([n for n in configs if n.startswith('H')]),pick([n for n in configs if 'vol' in configs[n]])])))
    print('Selected',winner,restricted,parent,len(cache),short,flush=True)
    def dominates(a,b):return a['net']>=b['net'] and a['mtm_dd']<=b['mtm_dd'] and a['robustness']>=b['robustness'] and (a['net'],a['mtm_dd'],a['robustness'])!=(b['net'],b['mtm_dd'],b['robustness'])
    for n,m in results.items():
        m['pareto']=not any(dominates(b,m) for b in results.values())
        m['targets']=bool(m['net']>=165000 and m['win_pct']>=75 and m['mtm_dd']<25000 and m['worst_day']>-10000 and m['recovery']>6 and min(m['nov'],m['dec'],m['onepct'],m['ex_day'])>0 and m['half']>=.9*m['net'] and m['delay1']>=.85*m['net'] and m['delay2']>=.8*m['net'])
    board=pd.DataFrame(results.values())
    for k in ['net','mtm_dd','recovery','robustness','delay1','delay2','half','both','sensitivity','ex_three','floor']:
        board['rank_'+k]=board[k].rank(method='dense',ascending=k in ['mtm_dd','sensitivity'])
    save('complete_portfolio_leaderboard',board.sort_values('net',ascending=False))
    save('execution_robustness_leaderboard',board[board.name==board.alias].sort_values('robustness',ascending=False))
    save('pareto',board[(board.name==board.alias)&board.pareto])
    save('screening_stresses',other)
    for file,pattern in [('profit_lock_threshold_results','R[0-9]'),('progressive_lock_results','System'),('volatility_protection_results','ATR|sigma|hybrid|trailing'),('d50_3_hybrid_results','H|D[0-9]'),('two_lot_portfolio_results','T|P6-OP|P6-[OP]'),('liquidity_analysis','volume|deviation|cancel|F|P6-R'),('component_attribution','F')]:
        save(file,board[board.name.str.match(pattern)])
    save('one_trade_per_day_results',board[board.name.isin([n for n,c in configs.items() if c.get('cap')==1])])
    for size in range(1,5):
        for terms in itertools.combinations(range(4),size):
            fac.append(dict(effect='*'.join(['lock','exclude','D50','execution'][i] for i in terms),
                **{k:sum(np.prod([2*int(n[i+1])-1 for i in terms])*m[k] for n,m in results.items() if n.startswith('F'))/8 for k in ['net','mtm_dd','delay1','both']}))
    save('factorial_effects',fac)
    choice=dict(winner=canon(winner),restricted=canon(restricted),T10_parent=parent,unique=len(cache),short=short,configurations=configs,aliases=aliases)
    (out/'selection.json').write_text(json.dumps(choice,indent=2))
    return choice,results,runs

def stress(study):
    choice,results,runs=study
    configs=choice['configurations']
    matrix=[];asym=[];risk=[];breach=[];amb=[];brackets=[]
    plan=json.loads((out/'research_configuration.json').read_text())
    for n in choice['short']:
        print('Stress',n,flush=True)
        c=configs[n];b=results[n]
        for r,k in itertools.product(rates,range(4)):
            rows=replay(c,k,k,r)[0]
            m=measured(n,rows)
            matrix.append(dict(rate=r,delay=k,**m,retained=m['net']/b['net'],degradation=b['net']-m['net'],dd_increase=m['mtm_dd']-b['mtm_dd'],
                win_change=m['win_pct']-b['win_pct'],trade_change=m['trades']-b['trades'],worst_change=m['worst_day']-b['worst_day']))
        for i,j in plan['asymmetric']:
            asym.append(dict(buy_rate=i,sell_rate=j,**measured(n,replay(c,br=i,sr=j)[0])))
        for key,values in [('fixed',[15,20,25]),('limit',[5000,7500,10000,12500])]:
            for amount in values:
                for r,k in [(rate,0),(.005,1)]:
                    rows,events,_=replay(c|{key:amount},k,k,r)
                    risk.append(dict(control=key,value=amount,rate=r,delay=k,**measured(n,rows)))
                    breach.extend(dict(name=n,limit=amount,delay=k,**x) for x in events)
        amb.append(dict(normal=b['net'],**measured(n,replay(c,ambiguous=True)[0])))
        def net(r):return sum(z['net'] for z in replay(c,br=r)[0])
        lo=0
        for hi in np.arange(.005,.201,.005):
            if net(hi)<=0:break
            lo=hi
        if lo<hi:
            for _ in range(8):
                mid=(lo+hi)/2
                if net(mid)>0:lo=mid
                else:hi=mid
        brackets.append(dict(name=n,positive=lo,nonpositive=hi if hi>lo else None))
    for file,data in zip(['slippage_latency_matrix','asymmetric_slippage_results','risk_control_results','daily_breaches','ambiguity_sensitivity','break_even_slippage'],[matrix,asym,risk,breach,amb,brackets]):save(file,data)

def studies(study):
    choice,results,runs=study
    day=[];parts=[];mc=[];pairs=[];omit=[];distributions={};neighbors=[];counts=[]
    for n,rows in runs.items():
        y=g.daily(rows)
        groups=defaultdict(list)
        for z in rows:
            for tag in [z['day'][:7],z['index'],z['side'],'expiry' if z['dte']==0 else 'nonexpiry',str(z['entry'].hour)+'h',z['reason'],
                        'armed' if z['lock_activation'] else 'unarmed','overlap' if z['simultaneous'] else 'solo']:
                groups[tag].append(z)
        for tag,sub in groups.items():parts.append(dict(bucket=tag,**measured(n,sub)))
        for d,val in zip(p.days,y):
            day.append(dict(day=d,name=n,net=val,trades=sum(z['day']==d for z in rows)))
            omit.append(dict(name=n,omitted=d,net=y.sum()-val))
        counts.append(dict(name=n,**{k:w for k,w in measured(n,rows).items() if k.startswith('consecutive')}))
    for block in [1,3,5]:
        rng=np.random.default_rng(650026+block)
        idx=(rng.integers(26,size=(10000,math.ceil(26/block),1))+np.arange(block))%26
        idx=idx.reshape(10000,-1)[:,:26]
        for n in choice['short']:
            sample=g.daily(runs[n])[idx]
            equity=np.c_[np.zeros(10000),sample.cumsum(axis=1)]
            dd=(np.maximum.accumulate(equity,axis=1)-equity).max(axis=1)
            if block==3:distributions[n]=dd
            net=equity[:,-1];streak=np.zeros(10000);longest=streak.copy()
            for col in sample.T:
                streak=(streak+1)*(col<0);longest=np.maximum(longest,streak)
            mc.append(dict(name=n,block=block,trials=10000,median=np.median(net),p05=np.percentile(net,5),
                dd95=np.percentile(dd,95),dd99=np.percentile(dd,99),loss=np.mean(net<0),max_losing_run=longest.max(),
                p95_losing_run=np.percentile(longest,95),**{f'dd{x}':np.mean(dd>=x) for x in [20000,30000,40000,50000]}))
            for ref in ['P6','P6-R','P6-O','P6-P']:
                delta=net-g.daily(runs[ref])[idx].sum(axis=1)
                pairs.append(dict(name=n,control=ref,block=block,p025=np.percentile(delta,2.5),median=np.median(delta),p975=np.percentile(delta,97.5),positive=np.mean(delta>.001)))
    for n,m in results.items():
        if not re.fullmatch('D[0-9]+_[35]',n):continue
        x,y=map(int,n[1:].split('_'))
        cells=[k for k in [n,f'D{x-5}_{y}',f'D{x+5}_{y}',f'D{x}_{8-y}'] if k in results]
        neighbors.append(dict(name=n,neighbors=' '.join(cells),net=m['net'],floor=m['floor'],
            min_neighbor=min(results[k]['net'] for k in cells),avg_neighbor=g.avg([results[k]['net'] for k in cells])))
    save('parameter_stability',neighbors)
    save('daily_pnl_comparison',day);save('breakdowns',parts);save('monthly_comparison',[x for x in parts if x['bucket'].startswith('2026')])
    save('monte_carlo_results',mc);save('paired_bootstrap_results',pairs);save('leave_one_session_out',omit)
    board=read('complete_portfolio_leaderboard')
    save('capital_requirements',board[['name','required','max_deployed','max_concurrent_lots','return_pct']])
    save('winner_concentration',board[['name','best_share','top3_share','ex_best','ex_three','ex_day','ex_two_days']])
    save('streak_counts',counts)
    save('strict_trades',[dict(name=n,**z) for n,rows in runs.items() for z in rows])
    # Attribute the signal-set changes to positions still occupied at each missed signal.
    normal=g.enrich(replay(R,legacy=True)[0]);delayed=g.enrich(replay(R,1,1,legacy=True)[0])
    changes=[]
    for label,left,right in [('removed',normal,delayed),('added',delayed,normal)]:
        for z in left:
            if any(w['key']==z['key'] for w in right):continue
            blocker=next((w for w in right if w['index']==z['index'] and w['entry']<=z['signal']<=w['exit']),{})
            changes.append(dict(change=label,key=z['key'],net=z['net'],blocking_signal=blocker.get('key'),blocking_exit=blocker.get('exit'),reason=blocker.get('reason')))
    save('eligibility_changes',changes)
    extra=[]
    for n,c in [('P6',{}),('P6-R',R),('D50_3',D),('BE15_10',L),('R13',X),('H2',X|D)]:
        for k in [0,1,2]:
            for treatment in ['legacy','single','strict','tick_no_volume']:
                cfg=c|({'single':True} if treatment=='single' else {})
                rows=replay(cfg,k,k,legacy=treatment in ['legacy','single'],bypass=treatment=='tick_no_volume')[0]
                extra.append(dict(treatment=treatment,delay=k,**measured(n,rows)))
    save('control_diagnostics',extra)
    return distributions

def testing():
    import test_kingmaker_phase6_5 as t
    t.h=sys.modules[__name__]
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
    (out/'automated_test_results.txt').write_text(stream.getvalue(),encoding='utf8')
    if not result.wasSuccessful():raise AssertionError(stream.getvalue())
    print(result.testsRun,'passed',flush=True)

def charts(study,draws):
    from html import escape
    import xml.etree.ElementTree as ET
    folder=out/'charts';folder.mkdir(exist_ok=True)
    choice,results,runs=study
    ns=['P6','P6-R','D50_3','H2','T10']
    palette=['#365d8d','#c04e24','#7749aa','#00816e','#947017']
    def header(title,caption):
        return ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="560" viewBox="0 0 1050 560" font-family="Segoe UI,sans-serif" fill="#133047"><rect width="100%" height="100%" fill="#f6f9fb"/>',
            f'<text x="36" y="44" font-size="25" font-weight="bold">{escape(title)}</text><text x="36" y="74">{escape(caption)}</text>']
    def end(key,s):
        s.append('<text x="36" y="540" font-size="13">KINGMAKER   /   6.5      •      DEVELOPMENT SAMPLE    /    NOV–DEC 2026</text></svg>')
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
    mat=read('slippage_latency_matrix')
    for n in choice['short']:
        data=mat[mat.name==n].pivot(index='rate',columns='delay',values='net')
        data.index=[f'{x:.2%}' for x in data.index]
        heat('stress_'+n,n+'   /   Execution stress',data,'Net INR thousands. Rows are adverse slippage per side. Columns are delay in minutes.')
    d=read('combined_latency_matrix').query("name=='P6-R'")
    heat('latency','P6-R   /   Isolating latency',d.pivot(index='entry_delay',columns='exit_delay',values='net'),'Legacy net INR thousands. Entry delay on rows and exit delay on columns, in minutes.')
    heat('activation','Profit protection grid',pd.DataFrame([dict(arm=x,lock=k,net=results['R'+str(i+1)]['net']) for i,(x,k) in enumerate(locks[:12])]).pivot(index='arm',columns='lock',values='net'),'Net INR thousands. Activation % on rows and locked % on columns. Blank cells were not tested.')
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
    paths={n:p.path(runs[n]) for n in ns}
    for k in ['equity','drawdown']:
        plot(k,'Minute MTM '+k,'INR by observed date. Open marks and realized costs.',{n:seq(paths[n][k]) for n in ns},[(i*375,d[5:]) for i,d in enumerate(p.days) if i%3==0])
    def bars(key,title,names,cols):
        plot(key,title,'INR by configuration',{k:seq([results[n][k] for n in names]) for k in cols},list(enumerate(names)),'bar')
    bars('comparison','Rule D versus premium locking',ns[:4],['net','delay1','delay2','both'])
    bars('hybrids','D50 hybrids',['H'+str(i) for i in range(1,10)],['net','floor'])
    bars('restricted','One two-lot trade per day',['P6-O','P6-P','T3','T9','T10'],['net','floor','mtm_dd'])
    bars('capital','Capital deployed and minimum starting cash',ns,['required','max_deployed'])
    bars('neighbors','Rule D neighbourhood',read('parameter_stability').name.tolist(),['net','floor'])
    plot('retention','Net profit retained (%)','Additional delay in minutes at 0.25% per side',{n:seq(100*mat[(mat.name==n)&(mat.rate==rate)].net.to_numpy()/results[n]['net']) for n in ns},list(enumerate(range(4))))
    board=read('execution_robustness_leaderboard')
    plot('risk','Risk and return','Net INR vertically, MTM drawdown INR horizontally',{'Unique rules':(board.mtm_dd,board.net),'Efficient':(board[board.pareto].mtm_dd,board[board.pareto].net)},style='scatter')
    detail=read('profit_lock_failure_analysis').query('entry_lag==1 and exit_lag==1')
    reason=detail.assign(label=detail.base_reason.fillna('added')).groupby('label').loss.sum()
    plot('reason','One-minute degradation by original exit','Legacy INR. Positive is lost profit.',{'Net loss':seq(reason.values)},list(enumerate(reason.index)),'bar')
    plot('trade','One-minute execution loss by signal','Legacy INR. Chronological union of original and delayed signals.',{'Net loss':seq(detail.sort_values('key',key=lambda x:x.str[-19:]).loss.values)},style='bar')
    for file,title,bags in [('daily','Daily P&L distribution',{n:g.daily(runs[n]) for n in ns[:2]}),
        ('bootstrap','Three-session block drawdown',{n:draws[n] for n in ns[:2]}),
        ('failure','Lock shortfall versus intended premium',{'P6-R':read('p6r_trade_forensics').query("reason=='lock'").shortfall.values})]:
        edges=np.linspace(min(map(min,bags.values())),max(map(max,bags.values())),17)
        plot(file,title,'Frequency by INR bin midpoint',{k:((edges[1:]+edges[:-1])/2,np.histogram(vals,edges)[0]) for k,vals in bags.items()},style='bar')

def output(study):
    choice,results,runs=study
    plan=json.loads((out/'research_configuration.json').read_text())
    assert hashlib.sha256((out/'research_configuration.json').read_bytes()).hexdigest()==(out/'preregistration.sha256').read_text()
    current=g.hashes()
    checks=[dict(file=k,original=w,current=current[k],unchanged=current[k]==w) for k,w in plan['original_hashes'].items() if not k.endswith('kingmaker_phase6_5_execution_research.py')]
    save('source_integrity',checks)
    assert all(x['unchanged'] for x in checks)
    (out/'final_module_hashes.json').write_text(json.dumps({k:w for k,w in current.items() if 'phase6_5' in k},indent=2))
    board=read('complete_portfolio_leaderboard')
    focus=['P6','P6-R','D50_3','P6-O','P6-P','H2','T10','F0111','T8','T3','T2','T9']
    table=g.table
    pick=lambda df:df[df.name.isin(focus)]
    show=board.copy().set_index('name').loc[focus].reset_index()
    selected=read('slippage_latency_matrix')
    save('full_stress_extremes',selected.groupby('name').agg(min_net=('net','min'),max_mtm=('mtm_dd','max'),max_loss=('worst_day','min')).reset_index())
    save('target_checks',[dict(name=n,profit=m['net']>=165000,win=m['win_pct']>=75,dd=m['mtm_dd']<25000,
        day=m['worst_day']>-10000,recovery=m['recovery']>6,months=min(m['nov'],m['dec'])>0,half=m['half']>=.9*m['net'],
        lag1=m['delay1']>=.85*m['net'],lag2=m['delay2']>=.8*m['net'],onepct=m['onepct']>0,exclude_day=m['ex_day']>0,
        beats_control=all(m[k]>results['P6'][k] for k in ['half','delay1','delay2','both'])) for n,m in results.items()])
    save('lock_spacing',[dict(name='R'+str(i+1),activation=t,locked=k,gap=t-k,net=results['R'+str(i+1)]['net'],
        floor=results['R'+str(i+1)]['floor']) for i,(t,k) in enumerate(locks[:12])])
    save('paper_pending',[dict(check=k,threshold=x,status='pending eligible timestamped observations') for k,levels in
        [('seconds',[1,3,5,10,15,30,45,60]),('spread_pct',[.25,.5,.75,1]),('freshness_s',[1,2,3,5]),
        ('method',['tick stop','completed candle + tick exit','bid liquidation','size and depth'])] for x in levels])
    diagnostic=read('profit_lock_failure_analysis')
    forensic=read('p6r_trade_forensics')
    for i,j,r,label in [(1,0,rate,'entry1'),(0,1,rate,'exit1'),(1,1,rate,'both1'),(2,2,rate,'both2'),(0,0,.005,'bp50'),(0,0,.0075,'bp75'),(0,0,.01,'bp100')]:
        seg=diagnostic[(diagnostic.entry_lag==i)&(diagnostic.exit_lag==j)&(diagnostic.rate_scenario==r)].set_index('key')
        for field in ['net','status','loss','winner_to_loss','reason']:
            forensic[label+'_'+field]=forensic.key.map(seg[field])
    save('p6r_trade_forensics',forensic)
    controls=[]
    for n,c in [('P6',{}),('P6-R',R),('BE15_10',L),('R13',X),('H2',X|D),('D50_3',D)]:
        for k in [0,1]:
            for once in (True,False):
                sub=replay(c|dict(once=once),k,k,legacy=True)[0]
                controls.append(dict(lag=k,once_per_index=once,**measured(n,sub)))
    save('reentry_controls',controls)
    for filename in ['complete_portfolio_leaderboard','execution_robustness_leaderboard','two_lot_portfolio_results','one_trade_per_day_results']:
        df=read(filename)
        if 'consecutive_trade_losses' not in df:save(filename,df.merge(read('streak_counts'),on='name',how='left'))
    quality="""# Coverage and execution limits

The development archive covers 26 observed dates across November and December 2026, with 172 candidate signals and 17 original active dates. Calendar gaps are absent from session denominators. December 9 has only 113 minutes per index and accounts for 524 missing underlying records. No signals on that date. See coverage.csv and missing_data.csv. All selected lookups were contiguous through 15:20 with observed prints through 15:23 for historical delay comparisons. Prices were never carried forward.

Fabio quote snapshots exist for December 9 and 10. The former had no candidate trades, and the latter is outside the replay archive. Neither supplies a synchronized quote path for the tested trades. No suitable unseen historical set was found. A minute offset is a candle-boundary scenario, not measured 60-second quote latency. Second-level delays, tick triggers, executable bids, spread, age and depth gates remain pending. No spreads have been imputed.

Phase 6 loaded the archived lot mapping (65 NIFTY, 20 SENSEX) with the inherited tick lookup, including family fallback where exact symbols were unavailable. These are inherited estimates pending contract-master verification. The cost model calls the existing fee calculator separately per fill. All times are IST. Candle volumes indicate activity, not displayed depth. A full fill at a stressed opening print is conditional. Even ample bar volume cannot establish a quote was executable. See volume_flags and prior_volume. Exposure is simulated against 300,000 INR per independent book.
"""
    (out/'data_quality_report.md').write_text(quality,encoding='utf8')
    forward=['P6','P6-R','D50_3',choice['winner'],choice['restricted']]
    (out/'forward_freeze.json').write_text(json.dumps({n:choice['configurations'][n] for n in forward},indent=2))
    (out/'paper_forward_validation_plan.md').write_text("""# Future paired paper protocol

No feed started or broker orders. Freeze forward_freeze.json and all code hashes before unseen observation. Compare P6, P6-R, D50_3, H2 and T10 on identical dates after December 26, 2026 with independent 300,000 INR accounts. Keep separate 0.50% adverse shadow ledgers. Never silently pool or delete failed sessions.

Use kingmaker_phase6_5_paper_log.py as a passive consumer. Supply actual timestamped depth to observe(), then pass each observation to Paper.record() with account name, unique event id, symbol, event and independently calculated order fees. Each book persists cash, inventory and append-only quote events in SQLite. The caller must supply actual upstream signals and quotes. The recorder never connects to a broker. Replay every recorded event under the pending grid. Compute spread as (ask minus bid) divided by midpoint, age from exchange to receipt. Reject crossed, stale, out-of-order or shallow books. Test fresh quotes after the signal is processed. Use the first eligible depth-weighted fill, record unfilled orders, retry pending exits and flag unresolved liquidation. Never add a second spread to a depth fill. Record both boundary-based exits and separate tick-monitored branches after activation. Use quote timestamps for second delays. Reconcile all ledgers and raw feed coverage daily.

Review without retuning at 25, 50, 75 and 100 completed trades. Require six complete unseen months AND at least 100 closed trades per candidate. Require after-cost expectancy above zero, profit factor above 1.5, positive 0.50% stressed net, observed MTM drawdown below 25,000 INR on 300,000, no unresolved execution or data issues and positive results after removing three largest winners. Report concentration, monthly stability, paired block intervals and eligibility changes. Any material rule change starts a new holdout. This is not live authorization.
""",encoding='utf8')
    images='\n\n'.join('!['+file.stem+'](charts/'+file.name+')' for file in sorted((out/'charts').glob('*.svg')))
    report=f"""# KINGMAKER Phase 6.5 | What changed when entries arrived late?

**Development research only. Retain the benchmarks. Paper-test H2 and T10 alongside them.** No candidate satisfied all normal and execution targets. All financial columns are INR after fees unless indicated.

## Finding

An extra minute at both ends cost P6-R 42,988.06 under the archived assumptions. The 42 signals common to both runs lost only 1,561.74 net. Seven signals that were no longer available had earned 37,261.78. Three replacements lost 4,164.54. Thus 96.4% of the reduction came from changes in trade membership. This is a net attribution. Large positive and negative matched changes offset each other.

A second controlled test allowed one entry per index per session. Without re-entry P6-R earned 128,688.20 normally and 131,957.04 delayed. Re-entry added 40,524.96 normally and subtracted 5,731.94 delayed. The 46,256.90 swing more than accounts for the 42,988.06 reduction. This is a separate counterfactual, not an amount to add to signal membership attribution.

Entry delay alone cost 37,075.01. Exit delay alone **added** 7,844.88. The interaction cost a further 13,757.93. Two minutes of entry delay left 109,686.98 versus 170,410.69 for exit delay alone. Within the one-minute exit-only test, delaying locks alone added 8,402.43, delaying D cost 3,289.49, delaying SuperTrend cost 1,380.86 and delaying square-off added 4,067.49. Those nonlinear experiments cannot be summed. Fixed stops were tested separately with a 15% stop because the control has none.

### Largest one-minute losses, including missed signals

{table(read('top_degradation'),'key status base_reason base_net net loss')}

Removed means a previous position still occupied that index. On December 22 the 09:25 SENSEX trade stayed open until 12:51, blocking the 11:20 winner. On November 30 the 09:20 SENSEX trade stayed open until 13:36, blocking the 12:05 winner. eligibility_changes.csv identifies the blocker on every altered signal. One fewer expiry trade and three fewer overlapping trades were observed. Restricting P6-R to one open trade reduced legacy normal net to 94,280.40 and one-minute net to 62,960.98. Degradation persisted without concurrent exposure.

The December 17 NIFTY 09:20, November 17 NIFTY 11:20 and November 18 SENSEX 09:45 winners flipped to losses. Their best delayed premium gains were 11.83%, 13.08% and 13.73%. All missed the 15% gate and exited by SuperTrend. Original activations fell from 37 to 29 and lock exits from 26 to 18. Fifteen of 26 original locks missed their intended price after slippage, yet all 26 closed positive. Signed premium shortfall totalled 5,731.88 before fee differences. Selling every ambiguous activation and touch at the next open reduced strict P6-R to 151,007.

With SENSEX expiry excluded, the unlocked 40/5 control lost 9,396.58 under one minute. Adding the lock increased the drop by 33,591.48, about 78% of P6-R's loss. Without exclusion, BE15_10 lost 60,173.15 versus P6's 13,851.15. The lock interacted with entries, exits and replacement trades. The percent is conditional on this matched comparison, not an independent causal constant.

## Reconciliation and execution models

The six original portfolios, 208 fill records and 48 benchmark scenarios reconciled to the archived precision. Reconstructed activation times agree with first threshold-crossing highs. Phase 6 stored the stop levels and D activation but no independent timestamp for arming the profit lock. Historical price adjustments use four decimals. This section and the latency diagnosis reproduce that convention and permit delayed square-off using actual later bars. The strict model below rounds buys up and sells down to the tick, uses previous completed volume of at least order size, and caps liquidation at 15:20 even in delay stress. control_diagnostics.csv separates the volume filter from the combined tick and cutoff change.

### Strict replay

{table(show,'name trades win_pct success net half delay1 delay2 both mtm_dd required worst_day recovery')}

Half means 0.50% each side, delay1 and delay2 use 0.25% each side, both means 0.50% plus one minute. Required is the minimum starting cash for the recorded historical path. It includes losses before later debits. Peak concurrent debit is usually lower. Neither figure includes a live safety margin.

{table(show,'name nov dec active avg_active avg_session gain2000 gain3000 gain5000 loss5000 loss10000 max_deployed')}

Gain columns count at-least days. Loss columns count strict exceedances. See complete_portfolio_leaderboard.csv for percentages of all 26 sessions and of active sessions. Consecutive loss **counts** are in streak_counts.csv. Legacy loss_streak and day_streak are cumulative INR losses in a streak.

## Selection and execution stress

The frozen plan produced {len(results)} labels and {choice['unique']} distinct parameter dictionaries before stress overlays. Aliases are mapped in selection.json. T3 and T6 coincide. T1 equals P6-R, H1 equals D50_3, H2 equals F0110. Separate configuration labels with identical realized paths do not provide independent evidence. The six-point screen uses normal, 0.50%, 1%, one and two minutes, and 0.50% plus one minute. Floor is minimum net over these cells. Robustness is worst stressed net divided by normal net. Net, negative MTM drawdown and retention define the Pareto set. Rankings use dense ties. The full 32-cell surface is separate.

* **H2** combines D50_3 with SENSEX 0 DTE exclusion and no profit lock. It led the one-minute, two-minute and combined tests and retained 89.56% in its weakest screening stress. Worst full-grid net was 151,978.98, while worst grid MTM drawdown reached 53,493.44. The peak risk is material.
* **F0111** adds a previous-volume gate of ten times quantity, a 3% absolute deviation limit and cancellation above two minutes to H2. It led normal and half-percent net and net after removing the three largest wins. Three minutes causes zero trades by definition. This is lost availability, not resilience. R15 had the smallest absolute 0.50% net change, about 2,810.
* **T8** isolates SENSEX under P6-R. It had the lowest normal MTM drawdown, highest recovery and lowest maximum drawdown across the shortlisted 32-cell grid (22,606.65). It concentrates index risk and has only 14 active days. T2 is the explicit one-open-across-indices restriction. T8 also holds one position by construction.
* **T10** takes only the first eligible two-lot signal per day with H4X, selected from the fixed simple hybrids before applying the cap. It uses D50_3, excludes SENSEX expiry, arms at +20% and locks +10%. It led the daily two-lot cohort. Removing three winners leaves 29,700.44. T3 had a higher win rate but lower profit. T9 applies the same cap to D50_3.
* D50_3 gained 13,466.47 over strict P6 across six improved days, unchanged elsewhere. November 30, December 16 and 22 supplied 11,871.46 of this gain. Excluding three largest winners leaves 106,324.81 against P6's 96,731.46. D55_3 ranks first by neighbouring minimum but is a grid endpoint with just one neighbour. D50_3 has three neighbours with normal net at least 172,279. Retain D50_3 as the better-supported simple comparison. Losing-day risk persists.
* H3X adds the original fixed lock to H2. It achieved 173,385.02 normal but only 131,734.34 at one minute. Adding the lock to D50_3 did not retain H2's advantage. Exclusion relies on very few SENSEX expiry observations. The factorial columns in F labels are lock, SENSEX exclusion, D50_3 and enhanced entry checks. factorial_effects.csv uses differences between means at positive and negative factor products for all 15 effects. These are descriptive contrasts.

## Lock spacing, volatility and risk

{table(read('profit_lock_threshold_results'),'name activations lock_exits successful failed lock_losses net delay1 both floor')}

R1 through R12 follow the specified activation and lock grid. R13 removes the lock. R14 and R15 use cost breakeven. Delaying activation to 20% with a 10% lock increased one-minute net to 143,265 but reduced normal net. At 20%, a 10-point gap outperformed both five and fifteen points on the stress floor. At 15%, widening the gap alone did not reliably help. R9 at 30/15 gave a better balance. No universal minimum gap is supported. A successful lock meets the intended stop after sale slippage. A positive exit can still fall short. The target in INR accounts for fees. Signed shortfall uses premium difference times quantity. The premature and prevented counts in the screen compare shared signals against R13, while added-trade losses are reported separately.

{table(read('progressive_lock_results'),'name net mtm_dd delay1 delay2 both floor')}

System D was most stable of the progressive variants but trailed R9 on the floor. The best volatility model was the hybrid at 137,800.29 normal and 104,758.80 floor. Its distance is the larger of 8% of peak or 1.5 times ATR7. ATR is the simple mean of completed true ranges from entry, with 5, 7 or 14 bars. Sigma uses two seven-bar log-return standard deviations times peak. The percentage trail is 10%. These arm at +15% and never loosen. No additional entry indicator was used.

H2 with a 5,000 daily halt reduced the worst day to 6,205.42 but net fell to 109,642.57. Its 10,000 halt actually lost 11,111.88 on the worst day. The 20% fixed stop left 168,002.70 and 35,694.63 drawdown. risk_control_results.csv compares each overlay at normal and combined stress. No clipping.

## Stability

{table(pick(read('monte_carlo_results').query('block==3')),'name median p05 dd95 dd99 loss dd20000 dd30000 dd40000 dd50000')}

Each of 15 shortlisted rules has 10,000 paired circular moving-block paths for each length 1, 3 and 5. Fixed-quantity daily INR returns are resampled together over 26 observations. Probabilities are fractions and drawdown uses daily closes. It can understate intraday drawdown. Leave-one-out and removal diagnostics subtract contributions without reoptimizing. H2 minus P6-R spans approximately −27,899 to +69,754 at the 2.5th and 97.5th percentiles for three-session blocks. Selection and reused development dates invalidate a claim of independent improvement. Only 17 original active sessions were available. Simulated paths are not independent market observations.

## Execution definitions and audit

Original five-minute KINGMAKER entry rules, prior-minute option selection, historical lot mapping, baseline fees, index concurrency and no same-boundary same-index re-entry are inherited. NIFTY has priority on a tie. New signals queue until the specified opening print. Pending and occupied indices reject duplicates. Fill affordability is checked on debit. Gates compare the observed opening premium with the prior completed quote, conditional on the opening print being available. The order schedule uses the first eligible exit. Rule D requires a completed high reaching its gate, strictly lower highs for the specified time and a lower close versus that lag on an aligned five-minute boundary. Protection changes following completed highs apply from the next bar. Gaps through previously armed stops use the open. Otherwise a touch is known after the completed bar and uses the following open. Simultaneous activation and breach is unknowable. The alternative next-open touch convention is reported separately. Daily halts use realized and prior-close liquidation after fees, cancel pending entries and sell at the next eligible opening with delay. No same-candle high-to-low path is inferred.

Strict historical fills are conditional candle approximations. Missing quotes prevent depth validation. See data_quality_report.md. Deployment is not authorized. Use paper_forward_validation_plan.md for prospective evidence. break_even_slippage.csv gives the first nonpositive bracket sampled at 50 bp increments then refined eight times. Discrete eligibility makes the function nonmonotonic. Rates are decimal fractions.

## Figures

{images}
"""
    (out/'KINGMAKER_PHASE6_5_FINAL_REPORT.md').write_text(report,encoding='utf8')

def main():
    register()
    prepare(f.k.prepare())
    reconcile()
    latency()
    study=evaluate()
    stress(study)
    draws=studies(study)
    charts(study,draws)
    testing()
    output(study)
    print('Completed',out)

if __name__=='__main__':main()
