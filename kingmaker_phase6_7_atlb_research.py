"""Offline KINGMAKER Phase 6.7. Causal translation of the user-supplied
Auto Trendline Breakout & Targets [PhenLabs] v3, Pine v6. Credit: PhenLabs.
No chart preview, backdating, alerts, broker connectivity or live operations.
"""
import json,hashlib,sys,unittest,io,math
from pathlib import Path
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
import kingmaker_phase6_6_h2_research as j
h,g,f,p,M=j.h,j.g,j.f,j.p,j.M
prior=p.DATA/'kingmaker_phase6_6_20261226_223542_213190'
out=p.DATA/f.localnow().strftime('kingmaker_phase6_7_%Y%m%d_%H%M%S_%f')
parents={k:v for k,v in json.loads((prior/'paper_freeze.json').read_text())['rules'].items() if k in ['C11','P6-R','T10']}
variants=['control','HTF','fresh break','swing stop','stop + half at 1R + BE','V4 + 2R and 60 bars','V4 + 3R and 90 bars','HTF + fresh break','HTF + stop','HTF + break + V4']
cases=[(.0025,0,0)]+[(r,i,i) for r in [.0025,.005,.01] for i in range(3) if (r,i)!=(.0025,0)]+[(.0025,1,0),(.0025,0,1)]
risk_set={3,4,5,6,8,9}
partial_set={4,5,6,9}
ht_set={1,7,8,9}
break_set={2,7,9}
def save(name,records):
    pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def read(name):return pd.read_csv(out/(name+'.csv'))
def inventory():
    roots=[g.f.ROOT,g.f.ROOT/'adaptive_paper_v2',prior,j.prior]
    files=[x for root in roots for x in root.iterdir() if x.suffix in ('.py','.md','.json','.csv')]
    return {str(x.relative_to(f.ROOT)):j.digest(x) for x in files if 'phase6_7' not in x.name}
def register():
    out.mkdir()
    cfg=dict(time=str(f.localnow()),credit='Auto Trendline Breakout & Targets [PhenLabs] v3, Pine v6 as supplied',
        control=parents,runs=[dict(parent=n,variant='V'+str(k),rule=s) for n in parents for k,s in enumerate(variants)],
        scenarios=cases,capital=300000,pivot=5,max_age=150,atr=14,buffer=.2,min_atr=1,max_atr=3,ema=50,
        HTF='20m from 09:15, exchange-shortened final interval. Prior HTF at start of containing bucket. Separate archived history groups.',
        management='Confirmed 5m boundaries. For late fills only use observed post-fill minute ranges. Stop first. Parent takes ties. Move stop after actual sale. Strict 15:20.',
        diagnostics='Full, common history dates, risk eligibility alone, ambiguity-date exclusion. No fitted thresholds. Tiny below ten trades.',
        hash=inventory())
    x=out/'research_configuration.json'
    x.write_text(json.dumps(cfg,indent=2),encoding='utf8')
    (out/'frozen.sha256').write_text(j.digest(x))
    print(out,flush=True)

def pivot(values,t,L=5):
    k=t-L
    return t>=2*L and values[k]>max(values[k-L:k]) and values[k]>=max(values[k+1:t+1])

def replace(line,old,k,price,closes,t):
    # All values in signed coordinates: support is a mirrored resistance.
    if old is None or price>=old[1]:return line
    slope=(price-old[1])/(k-old[0])
    if any(closes[q]>price+slope*(q-k) for q in range(k+1,t+1)):return None
    return k,price,slope

def crossing(line,t,previous,close):
    if not line or t-line[0]>150:return None,False
    k,y,s=line
    value=y+s*(t-k)
    return (None,True) if close>value and previous<=value-s else (line,False)

def levels(side,px,swing,atr):
    if swing is None or not np.isfinite([px,swing,atr]).all() or atr<=0:return None
    st=swing-side*.2*atr
    if side*(px-st)<atr:st=px-side*atr
    risk=side*(px-st)
    return (st,risk) if 0<risk<=3*atr else None

def candles(raw):
    grouped=defaultdict(list);minute={}
    for b in raw:
        if int(b['partial'] or 0):continue
        t=j.v.stamp(b['timestamp'])
        start=t.replace(hour=9,minute=15)
        m=int((t-start)/M)
        if not 0<=m<375:continue
        assert t not in minute
        minute[t]=b
        grouped[start+(m//5+1)*5*M].append(t)
    bars=[]
    for t,times in sorted(grouped.items()):
        if sorted(times)!=[t-i*M for i in range(5,0,-1)]:continue
        bars.append((t,max(float(minute[q]['high']) for q in times),min(float(minute[q]['low']) for q in times),float(minute[t-M]['close'])))
    return bars,minute

def reference_event(state,t,hi,lo,final=2,timeout=60):
    s,opened,px,stop,r,booked=state
    high,low=(hi,lo) if s==1 else (-lo,-hi)
    if low<=s*stop:return None,'BE' if booked else 'SL'
    if not booked and high>=s*px+r:
        if high>=s*px+final*r:return None,'TP2'
        return (s,opened,px,px,r,True),'TP1'
    if booked and high>=s*px+final*r:return None,'TP2'
    if t-opened>=timeout:return None,'timeout'
    return state,''

def indicator(bars,runner=False):
    sides=(1,-1)
    extremes={s:[] for s in sides};closes={s:[] for s in sides}
    old=dict.fromkeys(sides);lines=dict.fromkeys(sides)
    last=None;tr=[];atr=None;ema=None;count=0;prev_ht=None;bins={}
    state=None;results={}
    for t,(end,high,low,c) in enumerate(bars):
        start=end.replace(hour=9,minute=15)
        m=int((end-start)/M)
        begin=start+((m-1)//20)*20*M
        finish=min(begin+20*M,start+375*M)
        htclose=prev_ht[1] if prev_ht else None
        trend=int(np.sign(htclose-ema)) if count>=51 else 0
        val=max(high,last)-min(low,last) if last is not None else high-low
        last=c;tr.append(val)
        if t==13:atr=sum(tr)/14
        elif t>13:atr=(atr*13+val)/14
        blocked=state is not None;outcome='';sig=0
        if state:state,outcome=reference_event(state,t,high,low,3 if runner else 2,90 if runner else 60)
        row=dict(end=end,close=c,high=high,low=low,atr=atr,ht_count=count,trend=trend,ht_end=prev_ht[0] if prev_ht else None,
                 ht_close=htclose,ema=ema,bucket=begin)
        for s in sides:
            x=extremes[s];x.append(high if s==1 else -low);closes[s].append(s*c)
            ph=pivot(x,t)
            if ph:
                k=t-5
                lines[s]=replace(lines[s],old[s],k,x[k],closes[s],t)
                old[s]=(k,x[k])
            row['ph' if s==1 else 'pl']=ph
        for s in sides:
            side='CE' if s==1 else 'PE'
            broken=False
            if atr is not None:lines[s],broken=crossing(lines[s],t,closes[s][-2],s*c)
            swing=-s*old[-s][1] if old[-s] else None
            risk=levels(s,c,swing,atr)
            row[side+'_break']=broken
            row[side+'_swing']=swing
            row[side+'_risk']=risk[1] if risk else None
            if broken and trend==s and risk and not blocked and state is None:
                state=(s,t,c,risk[0],risk[1],False);sig=s
        results[end]=dict(row,reference_signal=sig,outcome=outcome)
        bucket=bins.setdefault(begin,[]);bucket.append(end)
        if end==finish and bucket==[begin+i*M for i in range(5,int((finish-begin)/M)+1,5)]:
            ema=c if ema is None else ema+2/51*(c-ema)
            count+=1;prev_ht=(finish,c)
    return results

def prepare(data):
    global matched
    j.out=out;j.prepare(data)
    allbars=[];signals=[];coverage=[]
    ready=defaultdict(list)
    for (group,idx),raw in data[1].items():
        bars,minute=candles(raw)
        records=indicator(bars)
        allbars.extend(dict(group=group,index=idx,**rec) for rec in records.values())
        for day in sorted({str(t.date()) for t in records}):
            sub=[rec for t,rec in records.items() if str(t.date())==day]
            ok=len(sub)==75 and sub[0]['ht_count']>=51
            ready[day].append(ok)
            coverage.append(dict(group=group,index=idx,day=day,bars=len(sub),ht_before=sub[0]['ht_count'],
                warm=sum(r['ht_count']<51 for r in sub),matched=ok,up=sum(r['CE_break'] for r in sub),down=sum(r['PE_break'] for r in sub)))
        for a in p.pool:
            if a.idx!=idx or a.t not in records:continue
            rec=records[a.t]
            assert abs(rec['close']-a.initial.close)<1e-6
            a.atlb=rec;a.risk=rec[a.side+'_risk'];a.breakout=rec[a.side+'_break']
            a.under=[]
            for u in range(365-a.start):
                b=minute.get(a.t+u*M)
                if b is None:raise ValueError(('missing spot minute',a.key,u))
                a.under.append((float(b['high']),float(b['low'])))
            signals.append(dict(key=a.key,side=a.side,trend=rec['trend'],warm=rec['ht_count']<51,aligned=rec['trend']==a.sign,
                breakout=a.breakout,risk=a.risk,atr=rec['atr'],swing=rec[a.side+'_swing'],expiry=a.expiry))
    assert len(signals)==len(p.pool)==172
    matched=[d for d in p.days if len(ready[d])==2 and all(ready[d])]
    save('signal_coverage',signals);save('indicator_bars',allbars);save('session_coverage',coverage)

def screen(a,k):
    if k in ht_set or k in (-8,-9):
        if a.atlb['ht_count']<51:return 'HTF warmup'
        if a.atlb['trend']!=a.sign:return 'HTF direction'
    if (k in break_set or k==-9) and not a.breakout:return 'no fresh break'
    if (k in risk_set or k<0) and a.risk is None:return 'invalid R'
    return ''

def resolve(low,high,stop,first,final):
    touch=first is not None and high>=first
    last=final is not None and high>=final
    if low<=stop:return 'stop',touch or last
    if last:return 'both' if touch else 'target',False
    if touch:return 'half',False
    return '',False

def scheduling(a,z,k,delay):
    # Determine the first *decision* in each competing process. Fills are
    # released only at their scheduled minute and only on the observed open.
    stop_at=int((z['decision']-a.t)/M)
    finish=z['j'];reason=z['reason']
    plans=[];amb=[];partial=None;end=365-a.start
    if k in risk_set:
        entry=a.sign*a.atlb['close'];r=a.risk
        target=entry+(2 if k==5 else 3)*r if k in (5,6) else None
        timeout={5:60,6:90}.get(k,math.inf)
        for u in range(5,min(stop_at,end),5):
            from_bar=max(u-5,z['i'])
            # Pending partial fills only shift the stop after their execution.
            booked=partial is not None
            if booked:from_bar=max(from_bar,partial)
            if from_bar>=u:continue
            bars=a.under[from_bar:u]
            high=max(x[0] if a.sign==1 else -x[1] for x in bars)
            low=min(x[1] if a.sign==1 else -x[0] for x in bars)
            first=entry+r if k in partial_set and not booked else None
            ev,unclear=resolve(low,high,entry if booked else entry-r,first,target)
            if unclear:amb.append(a.times[u])
            if ev=='half':
                partial=min(end,u+delay)
                plans.append((partial,z['quantity']//2,'TP1',u))
                continue
            if ev or u//5>=timeout:
                finish=min(end,u+delay)
                reason={'stop':'entry_stop' if booked else 'swing_stop','both':'TP2','target':'TP2','':'timeout'}[ev]
                stop_at=u
                if ev=='both':
                    partial=finish
                    plans.append((partial,z['quantity']//2,'TP1',u))
                break
    plans.append((finish,z['quantity']//2 if partial is not None else z['quantity'],reason,stop_at))
    return plans,amb

def inherited_ambiguities(a,z,c):
    if 'arm' not in c:return []
    for t in range(z['i'],min(int((z['decision']-a.t)/M),a.b)):
        if a.high[t]>=z['buy']*(1+c['arm']/100)-1e-9:
            floor=g.up(z['buy']*(1+c['lock']/100),a.tick)
            return [a.times[t+1]] if a.low[t]<=floor else []
    return []

def make_trade(a,c,k,r,i,d):
    z=h.order(a,c,i,d,r,r,False,'',False)
    plans,amb=scheduling(a,z,k,d)
    inherited=[t for t in inherited_ambiguities(a,z,c) if t<=a.times[plans[-1][3]]]
    legs=[]
    for t,q,why,decision in plans:
        raw=a.open[t]
        sell=h.price(raw,r,False,a.tick)
        fee=g.fee(a.idx,sell,q,False)
        legs.append(dict(j=t,decision=a.times[decision],fill=a.times[t],qty=q,reason=why,raw=raw,sell=sell,
            fee=fee,proceeds=q*sell-fee,volume=a.volume[t],volume_flag=a.volume[t]<q))
    q=z['quantity'];t=legs[-1]['j']
    assert sum(w['qty'] for w in legs)==q and a.start+t<=365
    gross=sum(w['qty']*(w['sell']-z['buy']) for w in legs)
    fee=sum(w['fee'] for w in legs)
    net=round(gross-z['entryfee']-fee,2)
    return dict(key=a.key,index=a.idx,day=a.day,side=a.side,symbol=a.sym,signal=a.t,entry=z['entry'],exit=a.times[t],buy=z['buy'],
        entry_raw=a.open[i],i=i,j=t,start=a.start+i,finish=a.start+t,quantity=q,debit=z['cost']+z['entryfee'],entry_fee=z['entryfee'],
        exit_fee=fee,fees=fee+z['entryfee'],reason=legs[-1]['reason'],net=net,gross=gross,legs=legs,rate=r,
        underlying=a.atlb['close'],R=a.risk,partial=len(legs)==2,ambiguities=amb,lock_ambiguities=len(inherited),lock_bars=inherited,
        slippage=q*(z['buy']-a.open[i])+sum(w['qty']*(w['raw']-w['sell']) for w in legs))

def parts(z,t):
    sold=[l for l in z['legs'] if l['j']<=t]
    return sum(l['proceeds'] for l in sold),z['quantity']-sum(l['qty'] for l in sold)

def liquidation(z,t,raw):
    value,q=parts(z,t)
    if q==0:return z['net']
    px=h.price(raw,z['rate'],False,p.lookup[z['key']].tick)
    return value+px*q-g.fee(z['index'],px,q,False)-z['debit']

def correlated(a,z):
    if z['side']!=a.side:return False
    if z['start']>=a.start:return True
    b=p.lookup[z['key']]
    t=a.start-b.start-1
    return liquidation(z,t,b.close[t])<0

def run(parent,k,r=.0025,i=0,d=0):
    c=parents[parent];rows=[];skips=[];cash=300000
    for day in p.days:
        live={};pending={};count=0;seen=set()
        for m in range(366):
            gone=set()
            for idx,z in list(live.items()):
                for l in z['legs']:
                    if l['fill']==p.starts[day]+m*M:cash+=l['proceeds']
                if z['finish']==m:
                    cash+=z['net']+z['debit']-sum(l['proceeds'] for l in z['legs'])
                    gone.add(idx);del live[idx]
            for a in p.signals[day,m]:
                why=''
                if a.idx in live or a.idx in gone or a.idx in pending:why='occupied or cooldown'
                elif a.idx=='SENSEX' and a.expiry[:10]==day:why='SENSEX expiry'
                elif parent=='T10' and (count or pending):why='daily cap or pending'
                else:why=screen(a,k)
                if why:skips.append(dict(key=a.key,day=day,reason=why))
                else:pending[a.idx]=a
            for idx,a in list(pending.items()):
                if m!=a.start+i:continue
                del pending[idx]
                why=''
                if parent=='C11' and any(correlated(a,w) for w in live.values()):why='correlated'
                elif a.volprev[i]<a.q:why='prior volume'
                elif not g.valid(a.open[i]):why='missing price'
                else:
                    z=make_trade(a,c,k,r,i,d)
                    if cash<z['debit']:why='capital'
                if why:
                    skips.append(dict(key=a.key,day=day,reason=why));continue
                cash-=z['debit'];count+=1
                z.update(first=count==1,reentry=idx in seen)
                seen.add(idx);rows.append(z);live[idx]=z
            assert cash>=0
        assert not live and not pending and (count<=1 or parent!='T10')
    assert len(rows)+len(skips)==len(p.pool)
    return rows,skips

def account(rows,days):
    # Track cash paid and received at the minute open, plus residual premium marks.
    dayno={d:i for i,d in enumerate(days)}
    flows=np.zeros(375*len(days));inventory=flows.copy()
    for z in rows:
        a=p.lookup[z['key']];base=375*dayno[z['day']]+a.start
        flows[base+z['i']]-=z['debit']
        for leg in z['legs']:
            t=leg['j']
            flows[base+t]+=leg['proceeds']
            inventory[base+z['i']:base+t]+=a.open[z['i']:t]*leg['qty']
        flows[base+z['j']]+=z['net']+z['debit']-sum(l['proceeds'] for l in z['legs'])
    cash=flows.cumsum();equity=cash+inventory
    return equity,round(max(0,-min(cash,default=0)),6)

def daily(rows,days):
    sums=Counter()
    for z in rows:sums[z['day']]+=z['net']
    return np.array([round(sums[t],2) for t in days])

def reconcile():
    global controls
    controls={}
    fills=pd.read_csv(prior/'trade_ledger.csv')
    day=pd.read_csv(prior/'leave_one_out.csv')
    surface=pd.read_csv(prior/'execution_stress_matrix.csv')
    checks=[];details=[];dailycheck=[]
    for n in parents:
        for case in cases:
            rows,skips=controls[n,case]=run(n,0,*case)
            r,i,d=case
            prev=surface[(surface.name==n)&(surface.rate==r)&(surface.entry==i)&(surface.exit==d)].iloc[0]
            eq,req=account(rows,p.days)
            checks.append(dict(parent=n,rate=r,entry=i,exit=d,trades=len(rows),wins=sum(z['net']>0 for z in rows),
                net=round(eq[-1],2),dd=j.v.dd(eq).max(),count_diff=len(rows)-prev.trades,win_diff=sum(z['net']>0 for z in rows)-prev.wins,
                net_diff=eq[-1]-prev.net,dd_diff=j.v.dd(eq).max()-prev.mtm_dd,capital_diff=req-prev.required))
            if case!=cases[0]:continue
            ledger=fills[fills.name==n].set_index('key')
            for z in rows:
                prev=ledger.loc[z['key']]
                leg=z['legs'][0]
                values=dict(signal=z['signal'],symbol=z['symbol'],entry=z['entry'],exit=z['exit'],quantity=z['quantity'],
                            reason=z['reason'],buy=z['buy'],sell=leg['sell'],entryfee=z['entry_fee'],exitfee=leg['fee'],net=z['net'])
                diff=[k for k,w in values.items() if (abs(w-prev[k])>.0001 if isinstance(w,(float,int,np.number)) else str(w)!=str(prev[k]))]
                details.append(dict(parent=n,key=z['key'],mismatch=' '.join(diff),**values))
            for t,y,close in zip(p.days,daily(rows,p.days),eq[374::375]):
                ref=day[(day.name==n)&(day.session==t)].net.iloc[0]
                dailycheck.append(dict(parent=n,day=t,net=y,difference=y-ref,equity=300000+close))
    save('reconciliation',checks);save('fill_checks',details);save('daily_checks',dailycheck)
    assert all(abs(w)<.011 for z in checks for k,w in z.items() if k.endswith('_diff'))
    assert not any(z['mismatch'] for z in details) and all(abs(z['difference'])<.01 for z in dailycheck)
    print('Reconciled',len(details),'trades and',len(checks),'cases',flush=True)

def summarize(rows,skips,base,days):
    a={z['key']:z for z in base if z['day'] in days}
    b={z['key']:z for z in rows if z['day'] in days}
    rows=list(b.values());shared=a.keys()&b.keys()
    eq,required=account(rows,days)
    y=daily(rows,days);x=np.array([z['net'] for z in rows]);active=len(set(z['day'] for z in rows))
    assert abs(sum(x)-eq[-1])<.01
    net=round(sum(y),2)
    def pct(n,d):return 100*n/d if d else None
    noentry=a.keys()-b.keys();added=b.keys()-a.keys()
    def failure(z):
        src=p.lookup[z['key']]
        return max(src.high[z['i']:z['j']],default=0)<1.05*z['buy'] and z['net']<0
    m=dict(sessions=len(days),active=active,trades=len(rows),wins=sum(x>0),losses=sum(x<0),win_pct=pct(sum(x>0),len(x)),
        pf=x[x>0].sum()/-x[x<0].sum() if any(x<0) else None,net=net,fees=sum(z['fees'] for z in rows),
        slippage=sum(z['slippage'] for z in rows),expectancy=net/len(x) if len(x) else None,
        nov=sum(w for t,w in zip(days,y) if t[5:7]=='11'),dec=sum(w for t,w in zip(days,y) if t[5:7]=='12'),
        worst_day=min(y),mtm_dd=j.v.dd(eq).max(),required=required,avg_active=net/active if active else None,avg_session=net/len(y),
        top3_pct=pct(sum(sorted(x[x>0],reverse=True)[:3]),net) if net>0 else None,ex_best=net-max(y),reentries=sum(z['reentry'] for z in rows),
        partials=sum(z['partial'] for z in rows),ambiguous=sum(len(z['ambiguities']) for z in rows),
        tiny='zero trades' if not len(x) else 'tiny' if len(x)<10 else 'development',
        matched=len(shared),missed=len(noentry),replacement=len(added),parent_net=round(sum(z['net'] for z in a.values()),2),
        matched_delta=sum(b[k]['net']-a[k]['net'] for k in shared),missed_net=sum(a[k]['net'] for k in noentry),added_net=sum(b[k]['net'] for k in added),
        winners_missed=sum(a[k]['net']>0 for k in noentry),winners_flipped=sum(a[k]['net']>0>=b[k]['net'] for k in shared),
        winner_sacrifice=sum(max(0,z['net']-b.get(k,{}).get('net',0)) for k,z in a.items() if z['net']>0),
        losses_skipped=sum(a[k]['net']<0 for k in noentry),losses_saved=sum(a[k]['net']<0<=b[k]['net'] for k in shared),
        loss_savings=sum(max(0,b.get(k,{}).get('net',0)-z['net']) for k,z in a.items() if z['net']<0),
        failed_parent=sum(failure(z) for z in a.values()),failed_skipped=sum(failure(a[k]) for k in noentry),
        skip_reasons=json.dumps(Counter(z['reason'] for z in skips if z['day'] in days),sort_keys=True))
    m['delta']=round(net-m['parent_net'],2)
    assert abs(m['delta']-m['matched_delta']+m['missed_net']-m['added_net'])<.01
    for t in [2000,3000]:
        count=sum(y>=t);m[f'days{t}']=count;m[f'active{t}_pct']=pct(count,active);m[f'all{t}_pct']=pct(count,len(days))
    return m

def peak(a,b):
    # Frozen parent horizon. Only the final open is known on the exit minute.
    assert a['i']==b['i'] and a['j']>=b['j']
    src=p.lookup[a['key']]
    def quote(t):return src.high[t] if t<a['j'] else src.open[t]
    window=range(a['i'],a['j']+1)
    t=max(window,key=lambda t:quote(t))
    q=a['quantity'];px=h.price(quote(t),a['rate'],False,src.tick)
    bound=px*q-g.fee(a['index'],px,q,False)-a['debit']
    sold,remaining=parts(b,t)
    mark=remaining*px-g.fee(a['index'],px,remaining,False) if remaining else 0
    return dict(key=a['key'],parent_exit=a['exit'],child_exit=b['exit'],reference_time=src.times[t],peak_reference=bound,
        parent_net=a['net'],child_net=b['net'],booked_proceeds=sold,open_qty=remaining,residual_liquidation=mark,
        child_at_parent_high=sold+mark-b['debit'],child_best_mark=max(liquidation(b,u,quote(u)) for u in window),
        parent_giveback=bound-a['net'],child_giveback=bound-b['net'],entry_debit=b['debit'])

def analyze():
    matrix=[];dailylog=[];ledger=[];leglog=[];reject=[];pairs=[];amb=[];sensitivity=[];normal=[];common=[];screenonly=[];partial_pairs=[];selection=[]
    for n in parents:
        for case in cases:
            r,i,d=case
            primary=case==cases[0]
            base=controls[n,case][0]
            all_runs={}
            for k in range(10):
                info=dict(parent=n,variant='V'+str(k),rate=r,entry_delay=i,exit_delay=d)
                rows,skips=run(n,k,*case) if k else controls[n,case]
                all_runs[k]=rows
                m=summarize(rows,skips,base,p.days)
                if k in [4,5,6]:
                    ref={w['key']:w for w in all_runs[3]}
                    partial_pairs.extend(dict(**info,**peak(ref[z['key']],z)) for z in rows if z['key'] in ref)
                ids={w['key']:w['net'] for w in base};new={w['key']:w['net'] for w in rows}
                for key in sorted(ids.keys()|new.keys()):
                    selection.append(dict(**info,key=key,status='matched' if key in ids and key in new else 'missed' if key in ids else 'replacement',
                        original=ids.get(key),modified=new.get(key),change=new.get(key,0)-ids.get(key,0)))
                m.update(info);matrix.append(m)
                if primary:
                    normal.append(m)
                    common.append(dict(**info,**summarize(rows,skips,base,matched)))
                ambiguous={w['day'] for w in base if w['lock_bars']}
                for z in rows:
                    ledger.append(dict(**info,**{key:x for key,x in z.items() if key not in ['legs','ambiguities','rate','lock_bars']}))
                    leglog.extend(dict(**info,key=z['key'],leg=l,**w) for l,w in enumerate(z['legs'],1))
                    if z['lock_bars']:
                        ambiguous.add(z['day'])
                        amb.extend(dict(**info,key=z['key'],bar=t,kind='inherited lock activation/touch') for t in z['lock_bars'])
                    if z['ambiguities']:
                        ambiguous.add(z['day'])
                        amb.extend(dict(**info,key=z['key'],bar=t,kind='underlying stop and target') for t in z['ambiguities'])
                keep=[day for day in p.days if day not in ambiguous]
                sensitivity.append(dict(**info,excluded=' '.join(sorted(ambiguous)),**summarize(rows,skips,base,keep)))
                reject.extend(dict(**info,**s) for s in skips)
                y=daily(rows,p.days);equity=300000+y.cumsum()
                dailylog.extend(dict(**info,day=day,net=val,equity=balance) for day,val,balance in zip(p.days,y,equity))
                parent={z['key']:z for z in base}
                records=[peak(parent[z['key']],z) for z in rows if z['key'] in parent]
                pairs.extend(dict(**info,**z) for z in records)
                denom=sum(max(0,z['peak_reference']) for z in records)
                m['denominator']=denom
                for prefix in ['parent','child']:
                    val=sum(z[prefix+'_net'] for z in records)
                    m[prefix+'_capture']=100*val/denom if denom else None
                    m[prefix+'_giveback']=sum(z[prefix+'_giveback'] for z in records)
            for k,screen_id,stop_id in [(-1,0,3),(-8,1,8),(-9,7,9)]:
                rows,skips=run(n,k,*case)
                test=summarize(rows,skips,base,p.days)
                results={m['variant']:m for m in matrix[-10:]}
                screenonly.append(dict(parent=n,rate=r,entry_delay=i,exit_delay=d,test='V'+str(stop_id),screen_only_net=test['net'],
                    screen_delta=test['net']-results['V'+str(screen_id)]['net'],management_delta=results['V'+str(stop_id)]['net']-test['net'],
                    **test))
        print('Completed',n,flush=True)
    for file,data in [('comparison',normal),('matched_dates',common),('stress_matrix',matrix),('peaks',pairs),('trades',ledger),('exit_legs',leglog),
        ('daily_equity',dailylog),('skipped_signals',reject),('exclude_ambiguous_dates',sensitivity),('risk_screen_diagnostics',screenonly)]:save(file,data)
    save('T10_decision',[z for z in normal if z['parent']=='T10'])
    save('first_T10_entries',[z for z in ledger if z['parent']=='T10'])
    save('partial_vs_V3_peaks',partial_pairs);save('signal_changes',selection)
    pd.DataFrame(amb,columns=['parent','variant','rate','entry_delay','exit_delay','key','bar','kind']).to_csv(out/'ambiguous_bars.csv',index=False)

def testing():
    import test_kingmaker_phase6_7_atlb as t
    t.k=sys.modules[__name__]
    log=io.StringIO()
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
    (out/'test_log.txt').write_text(log.getvalue(),encoding='utf8')
    if not result.wasSuccessful():raise AssertionError(log.getvalue())
    print(result.testsRun,'passed')

def report():
    cfg=out/'research_configuration.json'
    assert (out/'frozen.sha256').read_text()==j.digest(cfg)
    before=json.loads(cfg.read_text())['hash']
    after=inventory()
    save('preservation',[dict(file=k,sha256=w,unchanged=after.get(k)==w) for k,w in before.items()])
    assert before==after
    board=read('comparison');stress=read('stress_matrix');common=read('matched_dates')
    primary=lambda x:x[(x.rate==.0025)&(x.entry_delay==0)&(x.exit_delay==0)]
    rows=[]
    for n in parents:
        for case in cases:
            s=stress[(stress.parent==n)&(stress.rate==case[0])&(stress.entry_delay==case[1])&(stress.exit_delay==case[2])].set_index('variant')
            for l,r in [('V3','V4'),('V4','V5'),('V4','V6'),('V7','V9')]:
                rows.append(dict(parent=n,rate=case[0],entry_delay=case[1],exit_delay=case[2],control=l,test=r,
                   change=s.at[r,'net']-s.at[l,'net'],fee_change=s.at[r,'fees']-s.at[l,'fees'],dd_change=s.at[r,'mtm_dd']-s.at[l,'mtm_dd']))
    save('incremental_comparisons',rows)
    peak_rows=[]
    for (n,k),x in primary(read('partial_vs_V3_peaks')).groupby(['parent','variant']):
        denominator=x.peak_reference.clip(lower=0).sum()
        peak_rows.append(dict(parent=n,variant=k,matched=len(x),denominator=denominator,V3_net=x.parent_net.sum(),new_net=x.child_net.sum(),
            V3_capture=100*x.parent_net.sum()/denominator if denominator else None,new_capture=100*x.child_net.sum()/denominator if denominator else None,
            V3_giveback=x.parent_giveback.sum(),new_giveback=x.child_giveback.sum()))
    save('partial_capture',peak_rows)
    stress_summary=stress.groupby(['parent','variant']).agg(min_net=('net','min'),max_net=('net','max'),min_delta=('delta','min'),best_delta=('delta','max'),better=('delta',lambda x:int((x>0).sum()))).reset_index()
    save('stress_summary',stress_summary)
    table=g.table
    signals=read('signal_coverage')
    bars=read('indicator_bars')
    assert len(board)==30 and len(stress)==330 and len(read('daily_equity'))==8580
    coverage=read('session_coverage')
    first=board.query("parent=='T10'")
    parent_table=board[board.variant.isin(['V0','V1','V2','V3','V4','V7','V8','V9'])]
    rules='\n'.join(f'- V{i} — {v}' for i,v in enumerate(variants))
    testlog=(out/'test_log.txt').read_text()
    count=testlog.split('Ran ')[-1].split()[0]
    body=f"""# KINGMAKER 6.7 | Auto Trendline Breakout & Targets

**Decision: retain T10, C11 and P6-R unchanged.** None of the 27 modifications beat its own parent on net in any of the 11 execution scenarios. The 297 paired differences are dependent comparisons on the same dates. Do not extrapolate this result to a standalone indicator or to unseen data.

Causal Python translation of **Auto Trendline Breakout & Targets [PhenLabs]**, v3, from the user-supplied Pine v6. Credit to PhenLabs. No TradingView engine parity run was available. Reference plans, preview objects, visual history and alerts do not gate the strategy. This study uses no broker or order API.

## T10 decision

T10 takes the first eligible signal with two lots once per day. The original 16 trades earned 89,237.72 with 18,442.59 maximum open-mark drawdown. No later signal may follow a partial or final exit. All amounts below are INR after charges. Missed winners and avoided losses are counts of absent control keys and can coexist with replacements.

{table(first,'variant trades wins net delta mtm_dd matched winners_missed losses_skipped fees days2000 days3000')}

* V1 preserved 75% trade wins (9/12 versus 12/16). It gave up eight winning entries to skip two losses and added six replacements. Six shared trades had identical outcomes. Net fell 40,155.15 and drawdown increased. On 19 complete warmed sessions the smaller gap was still 14,310.77.
* V2 kept only three of the original entries, adding one. Its 3/4 wins conceal higher drawdown than V0. V7 and V9 each took only one trade. The small positive difference for V9 over V7 is one observation.
* V3 reduced drawdown to 8,103.96 but shared no original entry. All six trades were replacements. V3 minus a screen-only replay was exactly zero across all parents and stress cases. There is no measured evidence of the protective stop preventing a loss on these paths.
* V4 booked one lot on each of two T10 trades. It cost 2,168.64 versus V3, including 43.14 more fees. The combination helped some delayed runs, including about 691 with one minute at 0.25%. Neither case approached T10. V5 added the 2R target and 60-bar timeout together and lost another 379.52. V6 jointly added 3R and 90 bars and matched V4. The 90-bar timeout cannot bind before the intraday cutoff. A 60-bar timeout can only bind for early entries. Outcomes do not separate timeout effects from target effects.
* V8 omitted the November 16 loss during HTF warm-up. Its full-window advantage over V3 disappeared on matched dates. The source 3 ATR limit and same-bar crossing requirement were kept fixed.

{rules}

## Parent comparisons

{table(parent_table,'parent variant trades wins net mtm_dd matched matched_delta missed_net added_net reentries')}

Change equals matched delta minus missed control net plus replacement net, rounded only for display. A key is the index and signal time. The frozen contract is identical on a shared key. Performance includes re-entry, not a sum of hypothetical fixed-entry exits. Under V1, C11 improved its trade win rate and reduced drawdown but surrendered more than 90,000 of net. P6-R lost eleven re-entries and more than 76,000. V2 produced a loss for P6-R. The V8 screen did better than V3 in the full sample only by changing coverage. V7 and V9 are too sparse for an inference. See comparison.csv for every variant including the joint target/timeout cases and all requested cost, funding, concentration, monthly and frequency metrics.

A failed-breakout proxy for descriptive use is a losing parent with less than 5% favourable premium excursion before its exit. It was not an entry filter. V1 skipped one of T10's two such cases, V2 skipped one and the risk screen dropped both together with all twelve winners. V3 validity is evaluated at the KINGMAKER signal, not only when an ATLB line breaks. risk_screen_diagnostics.csv separately replays risk validity without changing exits. Failed and skipped counts do not identify causation.

### Coverage

The 26 observed dates are two independent historical inputs. Indicator state restarts at each source boundary (November 5 and December 21) as in the parent's underlying warm-up. Observed dates are not contiguous trading history. December 9 has 113 of 375 underlying minutes per index. No bars are invented or forward-filled. There are {len(bars)} complete five-minute bars across both indices and {int(coverage.warm.sum())} without enough completed HTF history. Excluded from the common-date view: {', '.join(d for d in p.days if d not in matched)}. Partial warm-up dates may still supply eligible signals in the full run. Missing intervening sessions can change pivots, ATR, line age and EMA. No claim of identical live chart state is made.

Among {len(signals)} parent candidates before portfolio and expiry checks, {int(signals.warm.sum())} lacked the required HTF history, {int(signals.aligned.sum())} aligned, {int(signals.breakout.sum())} had a fresh directional break, {int(signals.risk.count())} had valid R and {int((signals.aligned & signals.breakout & signals.risk.notna()).sum())} passed all three. A nonqualifying slope leaves a live line alone. A new qualifying but invalid line clears its predecessor. A prior tie rejects the pivot, a right tie does not. Crossings are consumed on every confirmed bar regardless of portfolio eligibility, ATR permitting. A line survives age 150 from the second pivot and expires at 151. Resistance is evaluated first.

{table(common[common.variant.isin(['V0','V1','V2','V3','V4','V7','V8','V9'])],'parent variant sessions trades net delta mtm_dd')}

### Partial booking versus V3

{table(pd.DataFrame(peak_rows),'parent variant matched V3_net new_net V3_capture new_capture V3_giveback new_giveback')}

For the main comparison, peaks.csv uses the identical V0 entry and fixed parent holding window. partial_vs_V3_peaks.csv repeats this diagnostic against V3. Peak reference is the best high before the control exit or its exit open, less adverse exit tick slippage, modeled full-sale charges and entry debit. The aggregate denominator sums positive reference peaks on shared signals only. Numerators are the respective sums of realized net for those signals. Empty or zero denominators are left undefined. Giveback is the sum of signed reference peak minus realized P&L. Booked proceeds after leg fees and estimated remaining after-fee liquidation are separate. Candle highs are hindsight upper bounds and never enter eligibility. No capture ratio can be inferred for T10 V3–V6 against V0 because no entries matched.

### Execution and integrity

The parent archive provides completed five-minute RSI, SuperTrend, Bollinger and pivot conditions, the prior-minute premium selection, historical lot mappings and volume gates. Two lots represented 130 NIFTY or 40 SENSEX units. All exclude SENSEX expiry day. The 300,000 accounts retain NIFTY priority, same-index exit cooldown and independent pending positions. C11 denies a correlated addition without an existing nonnegative completed liquidation mark including booked proceeds. T10 keeps 20/10 and P6-R 15/10 premium locks. C11 and T10 use Rule D 50/3 and P6-R 40/5. All preserve parent SuperTrend and 15:20 liquidation. All normal fills and daily changes reconcile to Phase 6.6. All 33 parent execution cases reproduce the archived counts, wins, net, intraday drawdown and historical funding within one paisa. See reconciliation.csv, fill_checks.csv and daily_checks.csv.

The 20-minute sequence is aligned to 09:15 IST, including the complete shortened 15:15–15:30 exchange interval. A bucket with missing bars is not counted. The previous completed bucket at the five-minute bar's **open** drives its trend. Pine index 50 requires 51 completed higher bars. EMA starts at the first close. ATR uses the mean of the first 14 true ranges then Wilder recursion. R is signed entry-to-opposite-swing distance with 0.2 ATR buffer, floored at one ATR, rejected above three ATR. Plans use signal close in spot points. Put levels mirror calls.

An ATLB touch is confirmed at the underlying five-minute boundary using only observed one-minute ranges since fill. Parent decisions take ties. Stop wins over a target in the same range. After TP1 fills, only subsequent minutes can hit the adjusted entry stop. A single bar reaching both targets books both lots as separate sales. An underlying stop at entry can still produce an option loss. The actual option open at the executable boundary plus additional delay is used with adverse tick rounding and separate fees per transaction. A stop is never priced at a synthetic option level. All pending exits are capped at 15:20. MTM is cumulative cash flow plus residual open premium value. Funding is the maximum cumulative cash deficit. Historical book depth was unavailable, so no guaranteed liquidity, second-level triggers or invented bid/ask prices are modeled.

No new underlying stop/target collision occurred on the observed replay. Inherited premium activation/touch ambiguities are logged separately, with the original next-bar arming convention. exclude_ambiguous_dates.csv removes the union of affected parent and child dates from both sides for each scenario. No daily paths are reoptimized. Removing those dates still left every modified P6-R below its parent at normal execution. Missing or tiny samples are flagged. No parameters were searched.

### Stress outcomes

{table(stress_summary,'parent variant min_net max_net min_delta best_delta better')}

The stress grid covers 0.25%, 0.50% and 1% per side with 0, 1 or 2 additional minutes on both legs plus entry-only and exit-only one-minute checks at 0.25%. stress_matrix.csv and signal_changes.csv contain matched, missed and replacement outcomes at each setting. partial_vs_V3_peaks.csv and incremental_comparisons.csv separate management from selection. Exit-leg fee and quantity records appear in exit_legs.csv. first_T10_entries.csv identifies the first accepted signal for each active day.

## Handoff

This heavily reused November–December development archive cannot validate an improvement. Keep all three parents unchanged. Before any promotion require at least six unseen months AND 100 completed trades per candidate with real timestamped quotes, executable depth, spread and processing-delay logging, matched parent books and resolved data and execution gaps. The one-trade mandate must remain separate. No monitoring, automation or live orders were started.

Reproduce from the project root with the existing virtual environment. The first command includes the tests and creates a fresh directory. The second runs them independently.

    .\\.venv\\Scripts\\python.exe -B kingmaker_phase6_7_atlb_research.py
    .\\.venv\\Scripts\\python.exe -B -m unittest -v test_kingmaker_phase6_7_atlb

{count} tests passed, zero failures. preservation.csv compares original source and prior results hashes. The frozen experiment configuration is protected by frozen.sha256.
"""
    (out/'KINGMAKER_PHASE6_7_DECISION.md').write_text(body,encoding='utf8')

def main():
    register()
    prepare(f.k.prepare())
    reconcile()
    analyze()
    testing()
    report()
    print('Completed',out)

if __name__=='__main__':main()
