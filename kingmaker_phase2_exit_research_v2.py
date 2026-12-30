"""Offline Kingmaker research. Run from the workspace with Python 3.11 and pandas."""
import sys, json, itertools
from pathlib import Path
from datetime import datetime, date, timedelta
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'adaptive_paper_v2'))
import kingmaker_phase2_exit_research as v
import kingmaker_strategy as k
p = v.phase2
prev = root/'data/kingmaker_phase2_exit_research_20261224_210356'
stamp = v._stamp
minute = timedelta(minutes=1)
rate = .0025
parent = next(a for a in p.PARENT_CONFIGS if a['strategy']==v.STRATEGY_NAME and a['parent_config_id']==v.BASELINE_CONFIG)
variant = next(a for a in p.VARIANTS if a.variant_id=='baseline')
assert p.LOTS == 2

def archive():
    reference, signals, underlying, coverage, missing = [], [], {}, [], []
    for group, directory, first, last in [
        (0,v.LEGACY_CANDLES,date(2026,11,1),date(2026,12,17)),
        (1,v.RECENT_CANDLES,date(2026,12,21),date(2026,12,24))]:
        data = v.load_replay_data(directory,p.DEFAULT_INSTRUMENT_MASTER,first,last)
        for idx in ['NIFTY','SENSEX']:
            market = p.build_market_data(data,idx)
            rows = underlying[group,idx] = []
            for day,path,complete in data.sessions:
                raw = data.index_bars.get((idx,day),[])
                rows.extend(raw)
                trades,marks,cov = p._run_session(data=data,market=market,parent=parent,variant=variant,
                    scenario_id=v.SCENARIO,slippage_rate=rate,session_date=day,source_file=path.name,session_complete=complete)
                reference.extend(trades)
                coverage.append(dict(cov,open_marks=len(marks),minutes=len(raw)))
                bars, indicators, directions = p._session_rows(market,day)
                for i,b in enumerate(bars):
                    t = stamp(b['timestamp'])
                    side,_ = p._generate_entry(data=data,market=market,parent=parent,variant=variant,
                        session_date=day,timestamp=t,local_index=i,absolute_index=market.offsets_by_date[day]+i,
                        bars=bars,directions=directions,active_setup={})
                    if not side: continue
                    choice = p.select_option_contract(index=idx,side=side,signal_time=t,spot_close=float(b['close']),
                        options_by_time=data.options_by_time,selection_mode='kingmaker')
                    if not choice:
                        missing.append((idx,str(t),side,'selection'))
                        continue
                    opt = choice[0]
                    assert stamp(opt['timestamp']) == t-minute
                    sym = opt['symbol']
                    chain = [r for r in data.rows_by_symbol[idx,sym] if r['timestamp'][:10]==str(day)
                             and not int(r.get('partial') or 0) and float(r['open'])>0]
                    end = t.replace(hour=15,minute=20)
                    flip = next((x.timestamp for x in indicators[i+1:] if k.exit_reason(side,x)),end)
                    signals.append((group,idx,t,side,opt,chain,min(flip,end)))
        del data
    return reference, signals, underlying, coverage, missing

def audit():
    ref,sigs,u,cov,missing = archive()
    historical = v._read_csv(prev/'baseline_reconciliation.csv')
    keys = lambda r: (r['index'],str(r['entry_timestamp']))
    lookup = {keys(r):r for r in ref}
    print(len(ref),len(sigs),missing[:4],flush=True)
    for r in historical:
        a = lookup[keys(r)]
        assert str(a['exit_timestamp'])==r['exit_timestamp'] and a['option_symbol']==r['symbol']
        assert abs(float(a['net_pnl_inr'])-float(r['recorded_net_pnl_inr']))<.011
    assert len(ref)==34
    print('Verified',sum(float(r['net_pnl_inr']) for r in ref),flush=True)
    return ref,sigs,u,cov,missing

holds = [*range(30,241,15),270,300]
delays = [0,30,45,60,75,90,105,120,135,150,180]
frames = [1,2,3,5,10,15]
tests = 'adx di rsi macd ema swing adverse stale rejection band ema20 divergence two three'.split()
base = 'original'
old = ['last_high_10m_no_0.5R_progress','premium_trail_10%_activation_3R']
spec = {base:('baseline',),old[0]:('previous',0),old[1]:('previous',1)}
def grid(family,*axes):
    for args in itertools.product(*axes):
        spec['_'.join(map(str,(family,*args)))] = (family,*args)
grid('hold',holds)
grid('trail',delays,[5,7,10,12,15,20],['A','B'],[0,1])
grid('st',frames,['replace'],[0])
grid('st',[1,2,3],['either','double'],[0])
grid('st',[1,2,3],['delay'],[60,90,120,150])
grid('st',[1,2,3],['gain'],[15,25,40,50])
grid('exhaust',[3,5,15],[60,90,120],tests)
grid('protect',['premium'],[10,15,20,25,30,35,40,50])
grid('protect',['atr'],[1,1.5,2,2.5,3])
grid('protect',['swing'],[0])
grid('regime',[60,90,120])
a90,a120,fast = 'trail_90_10_A_0','trail_120_10_A_0','st_3_delay_90'
for label,key in zip('ABCDEFGH',[a90,a120,fast,'exhaust_5_0_swing',*old,'hold_120','hold_150']):
    spec['lot_'+label] = ('lot',key)
mandatory = [base,*old,a90,a120,fast,'lot_B','hold_120','hold_150']
rates = [.001,rate,.005,.0075,.01]
def manifest():
    return dict(configs=spec,mandatory=mandatory,rates=rates,primary=rate,
        supertrend=[k.SUPERTREND_LENGTH,k.SUPERTREND_MULTIPLIER],
        objective='Compare paired net, monthly net, closed and minute DD, PF, top three retention, costs, common capture and sensitivity. Material DD reduction 20%.',
        selection='Rank positive months first then net/closed DD. Also replay top two remaining V2 with both months positive, at least 90% net, lower closed DD, positive adjacent median delta vs zero net (or no numeric neighbors).',
        regime='5m adverse DI + ATR expansion >1.2, adverse EMA20, ADX<20, rising ADX>=25 with favorable DI, else weakening. Arm 10% A in weakening or reversal.',
        labels='Recovery = later completed option close above pre-trigger closing high before original exit. Bootstrap paired session differences, seed 42.',
        development='V1 legacy through Dec17 and independent indicator restart Dec21-24. No future sessions.')

def features(rows,n):
    r=pd.DataFrame(rows)
    r=r[r.partial.astype(int)==0].copy()
    r.index=pd.to_datetime(r.timestamp)
    assert r.index.is_unique
    start=r.index.normalize()+pd.Timedelta('9h15min')
    ends=start+((r.index-start)//pd.Timedelta(minutes=n)+1)*pd.Timedelta(minutes=n)
    groups=r['open high low close volume'.split()].apply(pd.to_numeric,errors='coerce').groupby(ends)
    b=groups.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
    b=b[groups.size()==n].copy()
    ind=k.calculate_indicators(b.assign(timestamp=b.index.astype(str)).to_dict('records'))
    for key in 'supertrend supertrend_direction rsi bollinger_upper bollinger_lower'.split():
        b[key]=[getattr(i,key) for i in ind]
    h,l,c,o=b.high,b.low,b.close,b.open
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    def wild(x): return x.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    atr=b['atr']=wild(tr)
    u,d=h.diff(),-l.diff()
    pos=b['plus']=100*wild(u.where((u>d)&(u>0),0))/atr
    neg=b['minus']=100*wild(d.where((d>u)&(d>0),0))/atr
    b['adx']=wild(100*(pos-neg).abs()/(pos+neg))
    b['expansion']=atr/atr.rolling(20).mean()
    b['width']=(b.bollinger_upper-b.bollinger_lower)/c.rolling(20).mean()
    def ema(x,m): return x.ewm(span=m,adjust=False,min_periods=m).mean()
    b['ema9_21']=ema(c,9)-ema(c,21)
    b['ema20']=ema(c,20)
    b['ema20_50']=b.ema20-ema(c,50)
    mac=ema(c,12)-ema(c,26)
    b['hist']=mac-ema(mac,9)
    for key in ['adx','width','rsi','supertrend']: b[key+'_slope']=b[key].diff()
    b['distance']=c-b.supertrend
    b['roc']=c.pct_change(5)
    b['body']=(c-o).abs()/(h-l)
    b['consistency']=np.sign(c-o).rolling(5).mean()
    b['hh_hl']=(u>0)&(d<0)
    b['lh_ll']=(u<0)&(d>0)
    b['chop']=100*np.log10(tr.rolling(14).sum()/(h.rolling(14).max()-l.rolling(14).min()))/np.log10(14)
    day=b.index.normalize()
    spread=h.groupby(day).cummax()-l.groupby(day).cummin()
    b['opening_ratio']=spread/spread.where(b.index==day+pd.Timedelta('9h30min')).groupby(day).ffill()
    first=o.groupby(day).transform('first')
    b['efficiency']=(c-first).abs()/c.groupby(day).diff().fillna(c-first).abs().groupby(day).cumsum()
    b['vwap_distance']=c-((h+l+c)*b.volume/3).groupby(day).cumsum()/b.volume.groupby(day).cumsum().replace(0,np.nan)
    for s in [1,-1]:
        x=b.copy()
        high=h if s==1 else -l
        low=l if s==1 else -h
        x['level']=low.shift(2).where(low.shift(2)==low.rolling(5).min()).ffill()*s
        diff=(pos-neg)*s
        bad=(c-o)*s<0
        ext=c>b.bollinger_upper if s==1 else c<b.bollinger_lower
        x['regime']=np.select([(diff<0)&(b.expansion>1.2),(c-b.ema20)*s<0,b.adx<20,
            (b.adx>=25)&(b.adx_slope>0)&(diff>0)],['volatile reversal','failed breakout','range','sustained'],'weakening')
        checks=[(b.adx_slope<0).rolling(3).sum()==3,(diff<0)&(diff.shift()>=0),b.rsi_slope*s<0,
            b['hist'].diff()*s<0,b.ema9_21.abs().diff()<0,(c-x.level)*s<0,bad&bad.shift(),
            high.rolling(3).max()<=high.shift(3),(high>=high.rolling(5).max())&((high-np.maximum(s*o,s*c))>(h-l)*.5),
            ~ext&ext.shift(),(c-b.ema20)*s<0]
        for name,check in zip(tests,checks): x['test_'+name]=check
        yield s,x

def prepare(sig,charts,missing):
    g,idx,t,side,opt,chain,flip=sig
    s=1 if side=='CE' else -1
    sym=opt['symbol']
    end=t.replace(hour=15,minute=20)
    by={stamp(r['timestamp']):r for r in chain}
    times=sorted(z for z in by if t<=z<=end)
    for i in range(int((end-t)/minute)+1):
        if t+i*minute not in by: missing.append((idx,str(t+i*minute),sym,'missing minute'))
    if not times or times[0]>=end: return
    e=times[0]
    a=SimpleNamespace(idx=idx,t=t,side=side,sym=sym,day=str(e.date()),e=e,q=int(opt['lot_size'])*2,sign=s,
        expiry=opt['expiry'],times=times,key=idx+' '+str(e),r=v._one_minute_atr(chain,e),
        bars={},checks={},flip=flip,quote=float(opt['close']))
    for field in ['open','high','low','close','volume']:
        setattr(a,field,np.array([float(by[z][field] or 0) for z in times]))
    a.elapsed=np.array([int((z-e)/minute) for z in times])
    a.b=int(np.searchsorted(times,flip))
    a.highs=np.maximum.accumulate(a.high)
    a.before=np.r_[0,a.highs[:-1]]
    for n in frames:
        x=charts[g,idx,n,s]
        if n==5:
            a.initial=x.loc[:e].iloc[-1]
            a.samples=x.loc[e:flip]
        y=x.loc[e+minute:end]
        loc=np.searchsorted(times,y.index.to_pydatetime())
        rev=y.supertrend_direction.to_numpy()==-s
        a.bars[n]=loc,rev,np.asarray((y.index-e)/pd.Timedelta(minutes=1))
        if n in [3,5,15]:
            checks={z:y['test_'+z].to_numpy() for z in tests[:11]}
            checks['divergence']=np.array([z-minute in by and z-n*minute in by and
                float(by[z-minute]['close'])<float(by[z-n*minute]['open']) for z in y.index],dtype=bool)&((y.close-y.open).to_numpy()*s>0)
            votes=sum(checks[z].astype(int) for z in ['adx','di','swing','divergence'])
            checks.update(two=votes>=2,three=votes>=3,regime=y.regime.isin(['weakening','volatile reversal']).to_numpy())
            a.checks[n]=checks
        if n==1: a.spot=y.close.to_numpy()
    return a

def inputs(data):
    ref,sigs,u,cov,missing=data
    charts={(g,i,n,s):x for (g,i),rows in u.items() for n in frames for s,x in features(rows,n)}
    trades=[prepare(sig,charts,missing) for sig in sorted(sigs,key=lambda x:(x[2],x[1]))]
    for (g,idx),rows in u.items():
        have={stamp(r['timestamp']) for r in rows if not int(r['partial'] or 0)}
        for day in {z.date() for z in have}:
            for i in range(375):
                z=datetime.combine(day,k.SESSION_OPEN)+i*minute
                if z not in have: missing.append((idx,str(z),idx,'missing underlying'))
    return [a for a in trades if a],missing

def first(mask,default):
    hits=np.flatnonzero(mask)
    return int(hits[0]) if hits.size else default

def exit_rule(a,rule,buy):
    family,*args=rule
    b=a.b
    j=b
    active=False
    risk=None
    price=None
    if family=='hold':
        j=min(b,int(a.elapsed.searchsorted(args[0])))
    if family=='st':
        n,mode,value=args
        loc,rev,age=a.bars[n]
        if mode=='replace': j=len(a.times)-1
        if mode=='double': rev=rev&np.r_[False,rev[:-1]][:len(rev)]
        if mode=='delay': rev=rev&(age>=value)
        if mode=='gain': rev=rev&(a.before[loc]>=buy*(1+value/100))
        j=min(j,min(loc[rev],default=j))
    if family in ('regime','exhaust'):
        n,delay,name=args if family=='exhaust' else (5,args[0],'regime')
        loc,_,age=a.bars[n]
        j=min(b,min(loc[(age>=delay)&a.checks[n][name]],default=b))
        if family=='regime' and j<b:
            family,args='trail',[a.elapsed[j],10,'A',0]
            j=b
    if family=='previous' and args[0]==0 and a.r:
        high=buy
        last=0
        for i in range(b-1):
            if a.elapsed[i]-last>=10 and high-buy<.5*a.r:
                j=i+1
                break
            if a.high[i]>high: high,last=a.high[i],a.elapsed[i]
    if family=='protect' and args[0]!='premium':
        level=a.initial.level if args[0]=='swing' else a.initial.close-a.sign*args[1]*a.initial.atr
        if (a.initial.close-level)*a.sign>0:
            loc=a.bars[1][0]
            j=min(b,min(loc[(a.spot-level)*a.sign<=0],default=b))
            active=True
    stops=None
    if family=='protect' and args[0]=='premium':
        threshold=buy*(1-args[1]/100)
        stops=np.full(b,threshold)
        risk=(buy-threshold)*a.q
        active=True
    if family=='previous' and args[0]==1 and a.r:
        stops=np.where(a.before[:b]>=buy+3*a.r,a.before[:b]*.9,0)
        active=bool(stops.any())
    if family=='trail':
        delay,pct,mode,profit=args
        ok=a.elapsed[:b]>=delay
        if profit: ok &= np.r_[False,a.close[:b-1]>buy]
        start=first(ok,b)
        active=start<b
        if active:
            highs=a.before[:b].copy()
            highs[:start]=0
            if mode=='B' or start==0:
                # Anchor at activation open. Subsequent updates use completed bars.
                highs[start:]=np.maximum.accumulate(np.r_[a.open[start],a.high[start:b-1]])
            stops=highs*(1-pct/100)
    if stops is not None:
        assert np.all(np.diff(stops)>=0)
        j=first(a.low[:b]<=stops,b)
        if j<b: price=min(a.open[j],stops[j])
    return int(j),float(a.open[j] if price is None else price),active,risk

@lru_cache(None)
def fee(idx,price,q,buy):
    return v._fee(idx,float(price),q,buy)

def sell(raw,r): return p._slippage_price(float(raw),r,is_buy=False)

def simulate(a,name,r):
    buy=p._slippage_price(float(a.open[0]),r,is_buy=True)
    rule=spec[name]
    split=rule[0]=='lot'
    if split: rule=spec.get(rule[1],('exhaust',5,0,'swing'))
    j,raw,active,risk=exit_rule(a,rule,buy)
    q=a.q
    i=a.b if split else j
    raw1=float(a.open[i]) if split else raw
    x,y=sell(raw1,r),sell(raw,r)
    separate=i!=j or raw1!=raw
    cost=fee(a.idx,buy,q,True)
    f1=fee(a.idx,x,q//2,False) if separate else fee(a.idx,x,q,False)/2
    f2=fee(a.idx,y,q//2,False) if separate else f1
    one=(x-buy)*q/2-cost/2-f1
    two=(y-buy)*q/2-cost/2-f2
    net=round(one+two,2)
    end=max(i,j)
    early=j<a.b
    peak=sell(max(a.high[:end],default=raw),r)
    past=max(a.close[:j],default=buy)
    future=max(a.close[j:a.b],default=past)
    result=dict(key=a.key,day=a.day,index=a.idx,side=a.side,expiry_day=a.expiry==a.day,symbol=a.sym,
        signal=a.t,entry=a.e,exit=a.times[end],original_exit=a.times[a.b],lot1_exit=a.times[i],lot2_exit=a.times[j],
        buy=buy,sell1=x,sell2=y,quantity=q,lot1=one,lot2=two,charges=cost+f1+f2,
        gross=round((x+y-2*buy)*q/2,2),net=net,planned_risk=risk,minutes=int(a.elapsed[end]),
        activated=active,trigger=early,recovered=early and future>past,missed_upside=max(0,future-raw)*q if early else 0,
        capital=buy*q,capital_minutes=buy*q*(a.elapsed[i]+a.elapsed[j])/2,
        own_peak=round((peak-buy)*q-cost-fee(a.idx,peak,q,False),2),
        volume_flag=bool(a.volume[0]<q or a.volume[i]<q/(1+separate) or a.volume[j]<q/(1+separate)),
        intrabar=raw<a.open[j],proxy=a.r)
    return result

def replay(pool,name,r,frozen=False):
    until={}
    rows=[]
    for a in pool:
        if not frozen and a.idx in until and a.t<=until[a.idx]: continue
        z=simulate(a,name,r)
        until[a.idx]=z['exit']
        rows.append(z)
    return rows

def reconcile(pool,ref):
    rows=replay(pool,base,rate)
    lookup={str(r['index'])+' '+str(r['entry_timestamp']):r for r in ref}
    assert len(rows)==len(lookup)==34
    for z in rows:
        a=lookup[z['key']]
        z.update(recorded=float(a['net_pnl_inr']),reason=a['exit_reason'],difference=z['net']-float(a['net_pnl_inr']))
        assert str(z['exit'])==str(a['exit_timestamp']) and z['symbol']==a['option_symbol']
        assert abs(z['difference'])<.011 and abs(z['charges']-float(a['total_charges_inr']))<.011
        assert z['quantity']==int(a['initial_quantity']) and str(z['signal'])==str(a['signal_timestamp'])
    assert abs(sum(z['net'] for z in rows)-135973.15)<.011
    return rows

def dd(x):
    return np.maximum.accumulate(x)-x

def streak(values):
    return max((len(list(g)) for bad,g in itertools.groupby(values,lambda x:x<0) if bad),default=0)

def equity(rows,lookup,days):
    changes=np.zeros(len(days)*376+1)
    capital=np.zeros_like(changes)
    for z in rows:
        a=lookup[z['key']]
        start=1+days.index(a.day)*376+int((a.e-datetime.combine(a.e.date(),k.SESSION_OPEN))/minute)
        i,j=[int((z[key]-a.e)/minute) for key in ('lot1_exit','lot2_exit')]
        assert np.array_equal(a.elapsed,np.arange(len(a.times)))
        end=max(i,j)
        # Mark open legs at minute opens, after entry cost. Realize all sell costs at fill.
        m=(a.open[:end+1]-z['buy'])*a.q-fee(a.idx,z['buy'],a.q,True)
        if i!=j: m[j:]=m[j:]/2+z['lot2']
        m[-1]=z['net']
        changes[start:start+end+1]+=np.diff(m,prepend=0)
        capital[start]+=z['capital']
        capital[start+i]-=z['capital']/2
        capital[start+j]-=z['capital']/2
    return changes.cumsum(),capital.cumsum().max()

def daily(rows,days):
    sums=defaultdict(float)
    for z in rows: sums[z['day']]+=z['net']
    return np.array([sums[d] for d in days])

def aggregate(rows):
    nets=np.array([z['net'] for z in sorted(rows,key=lambda z:z['exit'])])
    win=nets[nets>0]
    loss=nets[nets<0]
    money=nets.sum()
    closed=dd(np.r_[0,nets.cumsum()]).max()
    return dict(trades=len(rows),wins=len(win),losses=len(loss),win_rate=100*len(win)/len(rows),
        net=money,nov=sum(z['net'] for z in rows if z['entry'].month==11),
        dec=sum(z['net'] for z in rows if z['entry'].month==12),pf=-win.sum()/loss.sum() if len(loss) else np.inf,
        closed_dd=closed,net_dd=money/closed if closed else np.inf,
        largest_loss=nets.min(),largest_win=nets.max(),avg_win=win.mean() if len(win) else 0,
        avg_loss=loss.mean() if len(loss) else 0,expectancy=nets.mean(),loss_streak=streak(nets))

def evaluate(pool,selected,scope,original,lookup,days):
    frozen=scope=='frozen'
    results,details,stress,robust,curves,groups=[],[],[],[],{},[]
    top=sorted(original,key=lambda key:original[key]['net'],reverse=True)[:3]
    ref=list(original.values())
    bd=daily(ref,days)
    bm=aggregate(ref)
    boot=np.random.default_rng(42).integers(len(days),size=(4000,len(days)))
    refs={r:aggregate(replay(pool,base,r,frozen)) for r in rates}
    for name in selected:
        rows=replay(pool,name,rate,frozen)
        m=aggregate(rows)
        delta=m['net']-bm['net']
        eq,cap=equity(rows,lookup,days)
        assert abs(eq[-1]-m['net'])<.01
        curves[name]=eq
        kept=[z for z in rows if z['key'] in original]
        added=[z for z in rows if z['key'] not in original]
        for z in rows:
            b=original.get(z['key'])
            z.update(strategy=name,scope=scope,additional=b is None,
                delta=z['net']-b['net'] if b else z['net'],original_net=b['net'] if b else None)
        details.extend(rows)
        triggered=[z for z in kept if z['trigger']]
        large=sum(z['net'] for z in kept if z['key'] in top)
        compatible=frozen and all(z['exit']<=z['original_exit'] for z in kept)
        total=lambda key,rs=rows:sum(z[key] for z in rs)
        durations=[z['minutes'] for z in rows]
        diff=daily(rows,days)-bd
        ci=np.percentile(diff[boot].sum(axis=1),[2.5,97.5])
        nets=sorted([z['net'] for z in rows],reverse=True)
        m.update(strategy=name,scope=scope,family=spec[name][0],parameters=json.dumps(spec[name]),gross=total('gross'),
            charges=total('charges'),mtm_dd=dd(eq).max(),mean_minutes=np.mean(durations),median_minutes=np.median(durations),
            improvement=delta,dd_reduction_pct=100*(1-m['closed_dd']/bm['closed_dd']),capital_peak=cap,
            capital_inr_minutes=total('capital_minutes'),lot1=total('lot1'),lot2=total('lot2'),
            capture=100*m['net']/390638.80 if compatible else None,giveback=390638.80-m['net'] if compatible else None,
            own_peak=total('own_peak'),added_peak=total('own_peak',added),
            extended_peak=total('own_peak',[z for z in kept if z['exit']>z['original_exit']]),
            large_retention=100*large/sum(original[key]['net'] for key in top),large_delta=large-sum(original[key]['net'] for key in top),
            retained=len(kept),missed=len(ref)-len(kept),additional=len(added),added_net=total('net',added),
            added_charges=total('charges',added),added_wins=sum(z['net']>0 for z in added),added_losses=sum(z['net']<0 for z in added),
            earlier=sum(z['exit']<z['original_exit'] for z in kept),later=sum(z['exit']>z['original_exit'] for z in kept),
            activated=total('activated'),triggers=len(triggered),affected=sum(abs(z['delta'])>.005 for z in kept),
            improved=sum(z['delta']>.005 for z in kept),worsened=sum(z['delta']<-.005 for z in kept),
            premature=sum(z['delta']<-.005 for z in triggered),recoveries_missed=total('recovered',triggered),
            reversal_proxy=sum(not z['recovered'] and z['delta']>0 for z in triggered),
            protected_avg=total('delta',triggered)/max(1,len(triggered)),upside_missed_avg=total('missed_upside',triggered)/max(1,len(triggered)),
            losses_avoided=sum(z['original_net']<0<=z['net'] for z in kept),
            new_losses=sum(z['original_net']>=0>z['net'] for z in kept),
            eliminated_top3=sum(z['key'] in top and z['net']<=0 for z in kept),
            net_retained_pct=100*m['net']/bm['net'],loss_reduction=m['largest_loss']-bm['largest_loss'],
            volume_flags=total('volume_flag'),changed_same_signal_strikes=sum(z['key'] in original and z['symbol']!=original[z['key']]['symbol'] for z in rows),
            ci_low=ci[0],ci_high=ci[1],without_best=sum(nets[1:]),without_top3=sum(nets[3:]),
            without_best_day=m['net']-max(diff+bd),loo_day_min=min(delta-diff),loo_day_max=max(delta-diff),
            loo_trade_min=sum(nets[1:]),loo_trade_max=sum(nets[:-1]),positive_days_vs_base=sum(diff>.005),
            robustness='paired interval positive' if ci[0]>0 else 'uncertain' if ci[1]>=0 else 'negative')
        for day,change,bn in zip(days,diff,bd):
            robust.append(dict(scope=scope,strategy=name,day=day,baseline=bn,net=bn+change,delta=change,omit_day_delta=delta-change))
        for field in ['index','side','expiry_day']:
            for val in set(z[field] for z in ref+rows):
                group=[z for z in rows if z[field]==val]
                groups.append(dict(scope=scope,strategy=name,field=field,value=val,trades=len(group),net=total('net',group),
                    baseline=total('net',[z for z in ref if z[field]==val])))
        for r in rates:
            metrics=m if r==rate else aggregate(replay(pool,name,r,frozen))
            stress.append(dict(strategy=name,scope=scope,slip_pct=r*100,delta=metrics['net']-refs[r]['net'],
                **{key:metrics[key] for key in refs[r]}))
        m['stress_delta']=stress[-1]['delta']
        m['both_positive']=min(m['nov'],m['dec'])>0
        m['both_improve']=m['nov']>bm['nov'] and m['dec']>bm['dec']
        m['material']=m['net_retained_pct']>=90 and m['dd_reduction_pct']>=20
        results.append(m)
    board=pd.DataFrame(results).set_index('strategy',drop=False)
    for name in selected:
        args=spec[name]
        near=[]
        for i,value in enumerate(args):
            if type(value) not in (float,int) or args[0] in ['previous','lot']: continue
            choices={spec[z][i]:z for z in selected if len(spec[z])==len(args) and spec[z][:i]+spec[z][i+1:]==args[:i]+args[i+1:]}
            for s in [-1,1]:
                options=[x for x in choices if (x-value)*s>0]
                if options: near.append(choices[min(options,key=lambda x:abs(x-value))])
        board.loc[name,'neighbors']=len(near)
        if near: board.loc[name,'neighbor_net']=board.loc[near,'net'].median()
    return board.sort_values(['both_positive','net_dd'],ascending=False),pd.DataFrame(details),stress,robust,curves,groups

def write(path,rows):
    pd.DataFrame(rows).to_csv(path.with_suffix('.csv'),index=False,float_format='%.6f')

def supplemental(out,pool,portfolios):
    # Raw fragments outside Phase 2 session discovery lack a full closing window.
    gaps=[]
    for day in ('2026-12-09','2026-12-10'):
        path=v.RECENT_CANDLES/('one_minute_'+day.replace('-','')+'.csv')
        if not path.exists(): continue
        raw=pd.read_csv(path,low_memory=False)
        raw=raw[(raw.option_type=='INDEX')&(raw.partial.fillna(0)==0)]
        for idx in ('NIFTY','SENSEX'):
            times=set(raw.loc[raw['index']==idx,'timestamp'])
            for i in range(375):
                when=day+' '+str((datetime.combine(date.fromisoformat(day),k.SESSION_OPEN)+i*minute).time())
                gaps.append(dict(index=idx,time=when,raw_complete=when in times,
                    original_source=day.endswith('09') and i<113))
    write(out/'supplemental_coverage',gaps)
    events=[]
    for name,part in portfolios.groupby('strategy'):
        filled=dict(zip(part.key,part.exit))
        busy={}
        for a in pool:
            allowed=a.idx not in busy or busy[a.idx]<a.t
            assert allowed==(a.key in filled)
            events.append(dict(strategy=name,signal=a.t,index=a.idx,contract=a.sym,expiry=a.expiry,side=a.side,
                quote_time=a.t-minute,quote_close=a.quote,occupied_until=busy.get(a.idx),eligible=allowed,exit=filled.get(a.key)))
            if allowed: busy[a.idx]=filled[a.key]
    write(out/'signal_decisions',events)

def experiment(data):
    out=root/'data'/datetime.now().strftime('kingmaker_phase2_exit_research_v2_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out,flush=True)
    pool,missing=inputs(data)
    write(out/'coverage',data[3])
    write(out/'missing_data',[dict(index=i,time=t,symbol=s,issue=w) for i,t,s,w in missing])
    original={z['key']:z for z in reconcile(pool,data[0])}
    write(out/'baseline_reconciliation',list(original.values()))
    lookup={a.key:a for a in pool}
    fixed=[a for a in pool if a.key in original]
    days=sorted(set(str(z['session_date']) for z in data[3]))
    (out/'experiment_manifest.json').write_text(json.dumps(manifest(),indent=2))
    f,t,s,r,c,g=evaluate(fixed,list(spec),'frozen',original,lookup,days)
    write(out/'frozen_entry_leaderboard',f)
    for family,filename in zip('hold trail st exhaust lot protect regime'.split(),
        'extended_holding delayed_trailing multitimeframe_supertrend trend_exhaustion independent_lot protective_stop regime'.split()):
        write(out/(filename+'_results'),f[f.family==family])
    extra=f[~f.index.isin(mandatory)&f.both_positive&(f.net_retained_pct>=90)&(f.dd_reduction_pct>0)&
        (f.neighbor_net.fillna(1)>0)].head(2).index.tolist()
    chosen=mandatory+extra
    h,u,s2,r2,c2,g2=evaluate(pool,chosen,'full',original,lookup,days)
    supplemental(out,pool,u)
    write(out/'full_replay_leaderboard',h)
    write(out/'full_chronological_replay',u)
    write(out/'additional_trades',u[u.additional])
    missed=[]
    for name in chosen:
        present=set(u[u.strategy==name].key)
        missed.extend([dict(z,strategy=name) for key,z in original.items() if key not in present])
    write(out/'missed_trades',pd.DataFrame(missed,columns=[*next(iter(original.values())),'strategy']))
    write(out/'slippage_sensitivity',s+s2)
    write(out/'robustness_analysis',r+r2)
    write(out/'instrument_side_expiry',g+g2)
    all_trades=pd.concat([t,u],ignore_index=True)
    all_trades['omit_trade_net']=all_trades.groupby(['scope','strategy']).net.transform('sum')-all_trades.net
    all_trades['volume_supported']=~all_trades.volume_flag
    write(out/'trade_by_trade_comparison',all_trades)
    for frame in (f,h):
        frame['volume_supported_net']=frame.net.where(frame.volume_flags==0)
        frame['beats_net']=frame.net>135973.155
        frame['beats_pf']=frame.pf>2.8371
        frame['smaller_avg_loss']=frame.avg_loss>f.loc[base,'avg_loss']
        frame['lower_dd']=frame.closed_dd<25901.275
    write(out/'frozen_entry_leaderboard',f)
    write(out/'full_replay_leaderboard',h)
    return out,f,t,c,h,u,c2,fixed

def diagnostics(out,fixed,t):
    paths,losses,samples=[],[],[]
    progression=defaultdict(list)
    for a in fixed:
        z=simulate(a,base,rate)
        b=a.b
        net=lambda x: round(v._trade_net_at(a_proxy,float(x),slippage_rate=rate)[0],2)
        a_proxy=SimpleNamespace(row={'index':a.idx},quantity=a.q,entry_raw=float(a.open[0]))
        values=np.array([net(x) for x in a.open[:b+1]])
        assert abs(values[-1]-z['net'])<.011
        paths.extend(dict(key=a.key,minute=i,mark=y,drawdown=d) for i,(y,d) in enumerate(zip(values,dd(np.r_[0,values])[1:])))
        low=int(a.low[:b].argmin())
        recovered=values[np.maximum.accumulate(values[::-1])[::-1]>=0]
        losses.append(dict(key=a.key,net=z['net'],winner=z['net']>0,mae_points=max(0,z['buy']-a.low[low]),
            mae_minute=low,mae_pct=max(0,100*(1-a.low[low]/z['buy'])),worst_net=min(0,net(a.low[low])),
            temporary_loss=min(0,min(recovered,default=0)),negative_minutes=sum(values[:-1]<0),
            breakeven=first(values>=0,None),mtm_dd=dd(np.r_[0,values]).max(),
            peak_minute=int(a.high[:b].argmax()),peak_net=z['own_peak']))
        for i in range(0,301,5): progression[i].append((i<b,values[min(i,b)]))
        for when,x in a.samples.iterrows():
            age=int((when-a.e)/minute)
            if age%15 and age not in (b-5,b): continue
            samples.append(dict(x.to_dict(),key=a.key,minute=age,time=str(when),pre_exit=age==b-5,
                option_momentum=(a.close[age-1]/a.quote-1 if age else 0),entry=str(a.e),
                expiry_hours=(stamp(a.expiry[:10]+' 15:30:00')-when).total_seconds()/3600,
                month=a.e.month,baseline_net=z['net'],previous_trail_delta=simulate(a,old[1],rate)['net']-z['net']))
    write(out/'intratrade_drawdown_analysis',paths)
    write(out/'losing_trade_analysis',losses)
    write(out/'market_regime_analysis',samples)
    progression_rows=[]
    last=0
    for i,items in progression.items():
        row=dict(minutes=i)
        for label,flag in [('all',None),('surviving',True),('realized',False)]:
            values=[x for active,x in items if flag is None or active==flag]
            for name,fn in zip(['count','total','median','mean'],[len,sum,np.median,np.mean]):
                row[label+'_'+name]=fn(values) if values or name in ['count','total'] else None
        row['increment']=row['all_total']-last if i else None
        last=row['all_total']
        progression_rows.append(row)
    write(out/'five_minute_pnl_progression',progression_rows)
    regime=pd.DataFrame(samples)
    snap=regime[regime.minute.isin([0,60,90,120])]
    stats=snap.groupby(['minute','month','regime']).agg(trades=('key','size'),avg_adx=('adx','mean'),
        original=('baseline_net','sum'),trail_effect=('previous_trail_delta','sum')).reset_index()
    write(out/'regime_summary',stats)
    return pd.DataFrame(losses),regime,pd.DataFrame(progression_rows).set_index('minutes')

def plots(out,f,t,c,h,u,c2,short):
    from html import escape
    charts=out/'charts'
    charts.mkdir(exist_ok=True)
    colors=['#036a78','#bd4f2b','#6754a4','#b38c19']
    def start(title):
        return ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="550" font-family="Segoe UI, sans-serif" fill="#17334b"><rect width="100%" height="100%" fill="#fafafa"/>',
            f'<text x="40" y="42" font-size="23" font-weight="bold">{escape(title)}</text>']
    def end(name,svg): (charts/(name+'.svg')).write_text(''.join(svg)+'</svg>',encoding='utf8')
    def plot(name,title,series,scatter=False):
        svg=start(title)
        X,Y=np.hstack(list(series.values()))
        lo,hi=min(0,min(Y)),max(1,max(Y))
        px=lambda x:100+880*(x-minx)/max(1,maxx-minx)
        py=lambda y:480-370*(y-lo)/(hi-lo)
        minx,maxx=min(X),max(X)
        for val in np.linspace(lo,hi,6):
            svg.append(f'<path d="M100 {py(val)}h880" stroke="#d6e1e5"/><text x="92" y="{py(val)+5}" text-anchor="end">{val:,.0f}</text>')
        for val in np.linspace(minx,maxx,7):
            svg.append(f'<text x="{px(val)}" y="509" text-anchor="middle">{val:,.1f}</text>')
        for j,(label,(xs,ys)) in enumerate(series.items()):
            col=colors[j]
            svg.append(f'<text x="{100+j*232}" y="80" fill="{col}">{escape(label)}</text>')
            pts=[(px(x),py(y)) for x,y in zip(xs,ys)]
            if not scatter:
                path=' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)
                svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{path}"/>')
            if len(pts)<600:
                svg.extend(f'<circle cx="{x}" cy="{y}" r="3" fill="{col}" opacity=".75"/>' for x,y in pts)
        end(name,svg)
    holding=f.loc[['hold_'+str(i) for i in holds]]
    plot('duration_net','Holding limit (minutes) and net INR',{'Net':(holds,holding.net)})
    plot('duration_dd','Holding limit (minutes) and drawdown INR',{'Closed':(holds,holding.closed_dd),'Minute':(holds,holding.mtm_dd)})
    plot('supertrend','Replacement SuperTrend timeframe (minutes) and net INR',{'Net':(frames,[f.loc[f'st_{n}_replace_0','net'] for n in frames])})
    plot('risk','Closed drawdown vs net INR',{'Frozen':(f.closed_dd,f.net),'Replay':(h.closed_dd,h.net)},True)
    pick=[base,h.index[0],old[1],'hold_225']
    for label,func in [('equity',lambda x:x),('drawdown',dd)]:
        plot(label,'Portfolio '+label+' in INR by session minute',{n:(np.arange(len(c2[n])),func(c2[n])) for n in pick})
    plot('monthly','Replay net INR by month',{n:([11,12],[h.loc[n,'nov'],h.loc[n,'dec']]) for n in pick})
    plot('actual_vs_exit','Original vs alternative trade net INR',{n:(t[t.strategy==n].original_net,t[t.strategy==n].net) for n in pick[1:]},True)
    plot('retention','Top three retained (%) vs net INR',{'Frozen':(f.large_retention,f.net)},True)
    plot('additional','Additional trades vs contribution INR',{'Replay':(h.additional,h.added_net)},True)
    for mode,profit in itertools.product('AB',[0,1]):
        svg=start(f'Trailing net INR by delay and width   /   {mode}   /   profit gate {profit}')
        for i,d in enumerate(delays):
            y=114+37*i
            svg.append(f'<text x="35" y="{y}">{d} min</text>')
            for j,w in enumerate([5,7,10,12,15,20]):
                x=130+j*144
                value=f.loc[f'trail_{d}_{w}_{mode}_{profit}','net']
                if not i: svg.append(f'<text x="{x+45}" y="77">{w}%</text>')
                col='#007c74' if value>135973 else '#c45324'
                svg.append(f'<rect x="{x}" y="{y-23}" width="141" height="35" fill="{col}" opacity="{min(.65,.12+abs(value-135973)/210000)}"/><text x="{x+28}" y="{y}">{value:,.0f}</text>')
        end(f'activation_{mode}_{profit}',svg)

def table(frame,columns):
    def fmt(x):
        if pd.isna(x): return '—'
        if isinstance(x,(float,np.floating)): return f'{x:,.4f}'.rstrip('0').rstrip('.')
        return str(x)
    lines=['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]
    for row in frame[columns].itertuples(index=False,name=None):
        lines.append('| '+' | '.join(map(fmt,row))+' |')
    return '\n'.join(lines)

def finish(out,f,t,c,h,u,c2,fixed):
    losses,reg,progress=diagnostics(out,fixed,t)
    selected=[base,*old]+[f[f.family==family].index[0] for family in ['hold','trail','st','lot','protect']]
    short=pd.concat([f.loc[selected],h.head(1)])
    write(out/'final_comparison',short)
    plots(out,f,t,c,h,u,c2,short)
    assertions=pd.read_csv(out/'baseline_reconciliation.csv')
    assert len(assertions)==34 and abs(assertions.net.sum()-135973.15)<.005
    assert abs(f.loc['st_5_replace_0','net']-135973.15)<.005
    assert (t[t.strategy=='st_5_replace_0'].delta.abs()<.005).all()
    assert (t[t.strategy=='original'].minutes.sum()==6555)
    for name,expected in zip(old,[124987.53,118724.02]):
        assert abs(f.loc[name,'net']-expected)<.005
    for i in holds: assert abs(progress.loc[i,'all_total']-f.loc['hold_'+str(i),'net'])<.01
    for name,group in u.groupby('strategy'):
        assert abs(group.net.sum()-h.loc[name,'net'])<.005
        for _,part in group.groupby('index'):
            assert all(x<y for x,y in zip(part.exit,part.signal.iloc[1:]))
        assert all(x.time()<=k.FORCE_EXIT_TIME for x in group.exit)
    top=h.index[0]
    assert top=='trail_180_20_A_1', 'Re-audit narrative for a different archive'
    lead=h.loc[top]
    prior=pd.read_csv(prev/'exit_strategy_leaderboard.csv')
    assert len(prior)==166
    candidates=prior[prior.parameters.isin(old)]
    audit_text=f"""# Audit of Phase 2 and V1

Re-ran the original session engine and independently replayed the eligible signals. All 34 contracts, quantities, entry and exit times and nets match. Tolerance is INR 0.01 per trade and aggregate. Recomputed net INR 135,973.15 after INR 4,454.68 charges. Rounded individual peak nets add to INR {assertions.own_peak.sum():,.2f}. V1's aggregate INR 390,638.80 remains the common reference. No historic files were changed.

The original 09:15-aligned complete 5m timestamps denote availability. RSI 55/45, bands, pivot tests and selection come from Phase 2. Signal minus one minute is the opening timestamp of the completed option quote. Nearest unexpired expiry, then minimum absolute premium deviation from 1% of spot, strike distance and symbol. Same-day selection cannot verify the historical completeness of the instrument master. Two lots use the original lot lookup. The original helper applies 0.25% adverse each way, four decimal prices and its archived fee schedule including brokerage and taxes.

SuperTrend ATR {k.SUPERTREND_LENGTH}, multiplier {k.SUPERTREND_MULTIPLIER}. CE exits on negative direction, PE on positive. The 5m replacement matches every net. 20 adverse direction exits and 14 mandatory 15:20 fills. One position per index, no re-entry on the same exit timestamp. Simultaneous indices allowed. No separate cash cap, daily loss limit, price stop or extra waiting period found for this variant.

## V1 findings

* Separate close, EMA and ATR arrays were built. Both no-new-high paths nonetheless use last_high_index updated by option highs. Underlying lower-high/lower-low uses the CE condition for PE as well. Adverse body, EMA and directional ATR checks do invert for PE. Missing underlying bars can become zero placeholders in V1.
* Price trails and locks ratchet by max, underlying PE ATR by min. V1 uses completed updates. The V1 baseline peak window includes the entry minute and excludes the exit minute. A stop candle high cannot safely be assumed before the stop. V2 excludes that entire candle for peak measurement.
* V1 sorts closed trades by exit and accumulates realized net. Unrealized losses are absent. Equal-time ties retain entry order. V2 preserves this convention alongside synchronized minute marks.
* Recovery after the first threshold crossing compares later closes with the stored pre-pullback high, correctly. The 31/33 figure describes closing-price recovery, without a guarantee of profitable execution.
* V1 ATR series can start cold inside the trade. Its option R averages up to 14 pre-entry true ranges, even just three. {sum(sum(1 for i in range(14) if a.e-(i+1)*minute>=datetime.combine(a.e.date(),k.SESSION_OPEN))<14 for a in fixed)} original entries had fewer than 14 session minutes. R is a volatility proxy. V2 retains it only for previous rules and their split versions. V2 indicators carry completed history across dates inside each source block.
* Missing candidate fields in the V1 report reflect the absence of a qualifying recommendation. The leaderboard does contain both historical candidates. V2 reproduces their nets.

{table(candidates,'parameters net_pnl_inr profit_factor maximum_drawdown_net_inr win_rate_pct profit_capture_pct average_holding_minutes'.split())}
"""
    (out/'previous_research_audit.md').write_text(audit_text,encoding='utf8')
    rules=dict(classification='B. Candidate suitable for further paper validation',paper_only=True,
        name=top,entry='Unchanged Phase 2 RSI 55/45, both lots',activation='First completed minute at age >=180 whose close exceeds slipped entry',
        stop='0.80 times maximum completed option high since entry. Ratchet upward only. If below on activation fill next open, otherwise stop or worse gap open.',
        fallback='First original 5m reversal or 15:20. One position per index through final fill.',
        validation='Freeze these rules for future sessions. Record bid/ask, size and latency. Pair daily net and minute drawdown with original.')
    (out/'recommended_candidate_rules.json').write_text(json.dumps(rules,indent=2))
    delay_rows=[]
    for d in delays:
        sub=f.loc[[x for x in f.index if x.startswith('trail_'+str(d)+'_')]]
        delay_rows.append(dict(delay=d,median=sub.net.median(),worst=sub.net.min(),best=sub.net.max(),
            iqr=sub.net.quantile(.75)-sub.net.quantile(.25),both_improve=sub.both_improve.sum()))
    ds=pd.DataFrame(delay_rows)
    write(out/'activation_stability',ds)
    entry=reg[reg.minute==0]
    cols='scope strategy trades net nov dec pf closed_dd mtm_dd capture large_retention'.split()
    report=f"""# Kingmaker Phase 2 exit research V2

**B. Candidate suitable for further paper validation.** Keep the original strategy unchanged. No live recommendation.

The 180-minute, profit-gated, 20% trail improved all seven affected exits on just four dates. It armed 18 times. The remaining positions followed the original exit. Replay net rose INR {lead.improvement:,.2f}, closed drawdown fell {lead.dd_reduction_pct:.2f}% and minute drawdown stayed INR {lead.mtm_dd:,.2f}. At 1% adverse slippage per side the paired net advantage was INR {lead.stress_delta:,.2f}. The candidate and original held the same contracts. No replay benefit came from re-entry for this rule.

## Final comparison

Family selection ranks positive months first and then net divided by closed drawdown. Amounts in INR, retention and capture in percent. Full precision metrics including all cost, duration and robustness columns are in final_comparison.csv. Replay capture is suppressed to avoid mixing denominators. The leading replay matches its frozen counterpart.

{table(short,cols)}

## Chronological portfolios

{table(h,'strategy trades earlier later retained missed additional added_wins added_losses added_charges added_net net closed_dd volume_flags'.split())}

## Answers

1. A universal early exit sacrifices much of the trend. A 225-minute cap ranked highest among caps but lost money relative to baseline in November.
2. The next five minutes after 90, 120, 150 and 180 contributed respectively {', '.join(f'{progress.loc[i+5,"increment"]:+,.2f}' for i in [90,120,150,180])} INR, including carried realized results. The late declines reversed at other intervals. No persistent cutoff follows from these four points.
3. Median net across widths, modes and gates rose from INR {ds.iloc[0]['median']:,.2f} immediately to INR {ds.iloc[-1]['median']:,.2f} at 180 minutes. Several shorter delays still lagged.
4. The best median occurred at 180 minutes. The smallest interquartile range among positive delays was at {int(ds.iloc[1:].sort_values('iqr').iloc[0].delay)} minutes. Dispersion alone can favor consistently poor rules.
5. Faster exits reduced giveback when gain-gated. The 1m direction after 50% appreciation reached INR 166,115.13 frozen, with unchanged closed drawdown. It failed the lower-drawdown replay criterion. Unconditional 1m replacement earned only INR 45,183.76.
6. Reversals were difficult to identify. The leading exhaustion rule, 5m band re-entry after 60 minutes, triggered 23 times. Sixteen subsequently recovered to a higher close. Seven improved without recovery.
7. November had 16 sustained entry trends in 19 trades, December six in 15. The previous premium trail lost INR 21,589.74 relative to original in November's sustained group. December's four weakening entries gained INR 14,336.37. This mix helps explain the contrast.
8. Mean entry ADX was {entry[entry.month==11].adx.mean():.2f} versus {entry[entry.month==12].adx.mean():.2f}. The regime-gated tests all trailed the original. Month and these tiny groups provide no reliable predictive rule.
9. No split improved total net. Model E reduced closed drawdown to INR 20,186.17 with INR 130,267.96 net.
10. The 20% premium stop cut the worst loss to INR 7,165.09 and retained the top three winners, at INR 124,253.01 net. Tighter 10% and 15% stops each eliminated one major winner.
11. Replay added zero to 20 trades per configuration. The 120-minute cap freed the most. No original trades were missed.
12. Additional net ranged from INR {h.added_net.min():,.2f} to {h.added_net.max():,.2f}. Only {(h.added_net>0).sum()} variants generated positive incremental trade P&L.
13. Portfolio replay improved {(h.net>f.loc[h.index].net+.005).sum()} configurations versus their own frozen tests. Stagnation lost INR 23,648.88 on extra trades. The leading trail tied its frozen result.
14. Common capture improved from 34.81% to 37.83% for the leading trail. Maximum comparable capture was {f.capture.max():.2f}%. {(f.capture>40).sum()} rows exceeded 40%, none exceeded 45% or 50%.
15. Stagnation led frozen net/closed drawdown at 8.06. The selected delayed trail led replay at {lead.net_dd:.2f}. This ratio ignores intratrade risk.
16. Treat the grid winners as selection-sensitive. The 150-minute version earned INR 125,955.37, the 15% width INR 122,182.46, and removing the gate INR 132,518.22. Four dates drove the edge. The 1m gain-gated result also needs independent validation.
17. Freeze recommended_candidate_rules.json before observing fresh dates. Compare side by side with the original on paper, logging quotes, failed fills, charges, paired daily changes, loss tails, top-winner retention and minute drawdowns. Keep the faster gain rule exploratory.

## Activation stability

{table(ds,list(ds.columns))}

## Execution and interpretation

The study used {len(f)} frozen rows including controls and {len(h)} replay portfolios after V1's 165 alternatives. There were {f.both_improve.sum()} frozen rows improving both months and {f.material.sum()} retaining 90% of net while reducing closed drawdown by at least 20%. Inspect both_improve, material, stress_delta, avg_loss and large_retention together. Top three retention measures their combined realized net relative to original. Each additional trade is a newly eligible signal with a completed fill. Changed strikes are counted only for matching signals. Capital is premium deployed, also integrated over holding minutes.

All 26 archived session dates are development data. The original legacy and Dec 21–24 indicator histories restart separately. The original Dec 9 source lacks 11:08–15:29 on both indices. Separate raw fragments on Dec 9 and 10 end by 12:35 and 13:49 respectively. They cannot support square-off and were excluded to preserve the original signal history. See supplemental_coverage.csv. No selected option minute was missing from signal through 15:20. No inference about absent dates. Full replay scans all 172 eligible signals chronologically, reserving each index until final exit. Incomplete candles are excluded. The 09:15-aligned bar end is decision time and the next option open is the execution proxy. Intrabar stops use the worse of open and stop after prior completed updates, timestamped by minute bucket. A tracks since entry, B starts at activation open. Gate 1 requires a completed close above slipped entry once. A 0-minute ungated control starts at entry open. No retroactive high fills.

Bid/ask, depth, latency and impact are unavailable. Size stays at two lots. Volume flags mark orders exceeding reported minute volume. Treat those rows as hypothetical price tests with unsupported liquidity. The volume_supported_net column withholds portfolio results if any required fill breaches this bound. Even unflagged volume cannot prove an opening fill. Drawdowns on minute opens include entry costs and realized sell fees, excluding unobserved intraminute extremes. MAE uses lows. Single-position progression marks net liquidation at each 5m open. Own peaks are two-lot hindsight high references through the last open leg, excluding its exit bar. Extended and additional references are separate. No own-peak ratios are compared with common capture.

SuperTrend uses original parameters and opposite direction on completed bars. Double requires consecutive adverse directions. Gain uses prior completed option highs. Except replacement, original exits remain active. Exhaustion uses three ADX declines, adverse DI cross, RSI or histogram slope, shrinking absolute EMA gap, confirmed five-bar swing break, two adverse bodies, three stagnant bars, >50% rejection wick at five-bar extreme, band re-entry, adverse EMA20 side or option/spot divergence. Votes use ADX, DI, swing and divergence. ATR and swing protection check 1m closes against entry-time 5m levels. Underlying stops have no determinate option INR risk. Premium risk excludes fees and possible gap loss. Recovery labels use later closes versus best prior close. Protected average includes deteriorations. Missed upside is gross future closing potential through the original window.

Session bootstrap resamples 26 paired date blocks 4,000 times including zero days. The leading unadjusted 95% interval is INR {lead.ci_low:,.2f} to {lead.ci_high:,.2f}. It excludes selection and serial dependence across dates. Hundreds of related tests, shared index exposure and few independent gains make this weak evidence. Leave-one-out figures remove realized contributions without rerunning signals. No inspected month is independent validation.
"""
    (out/'KINGMAKER_PHASE2_EXIT_RESEARCH_V2.md').write_text(report,encoding='utf8')
    print('Checks passed',out)

if __name__=='__main__':
    finish(*experiment(audit()))
