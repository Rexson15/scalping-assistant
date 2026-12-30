"""Isolated historical and quote-only Kingmaker Phase 5 research."""
import argparse, ast, csv, hashlib, json, math, os, sqlite3, time, sys
from pathlib import Path
from datetime import date,datetime,timedelta
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import pandas as pd
import kingmaker_phase4_peak_research as k
p,v,M,CASH,IST=k.p,k.v,k.M,k.CASH,k.IST
ROOT=p.ROOT
PREV=p.DATA/'kingmaker_phase4_peak_20261226_011313'
SOURCE=Path(__file__).resolve()
P={**k.P,'P6':dict(model=p.A,rule_d=True),'P7':dict(model=p.A,money=6000,rule_d=True),
   'P8':dict(k.P['P4'],rule_d=True),'P9':dict(k.P['P4'],rule_d=True,money=6000)}
names=dict(zip(P,['Original','V2','V2 + stop','Daily','V2 + stop + daily','Rule D','D + stop','D + daily','D + stop + daily']))
DSET=set(list(P)[5:])
DAILY={'P4','P5','P8','P9'}
STOP={'P3','P5','P7','P9'}
def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.6f')
def manifest():
    data=k.manifest()
    data['dependencies'][Path(k.__file__).name]=p.digest(Path(k.__file__))
    data.update(version='5.0',source=p.digest(SOURCE),parameters=P,names=names,
        primary=['P6 vs P1','P7 vs P6'],other='exploratory',development_dates=sorted(pd.read_csv(k.P3/'v2_improvement_concentration.csv').day.tolist()),
        rules='D at 5m boundaries, max completed high >=1.4 slipped buy, last five highs strictly lower than running max, close < close five minutes earlier, next open. SuperTrend and 15:20 retained.',
        stop='Gross 6000 divided by position quantity, stop rounded upward to tick, worse opening gap then sell slippage.',
        daily='Session high at least 10000 and giveback >=5000 on prior completed marks net of entry fees, liquidate and halt.',
        sensitivity='Only P6. 30,35,40,45,50 pct or 3,4,5,6,7 minutes one factor at a time.',seed=p.SEED)
    data.pop('experiments',None)
    return data

def reconcile():
    global peaks
    peaks=pd.read_csv(PREV/'trade_peak_reconstruction.csv').set_index('key')
    prior=pd.read_csv(PREV/'portfolio_trades.csv')
    summary=pd.read_csv(PREV/'chronological_portfolio_comparison.csv').set_index('strategy')
    audit=[]
    for n in list(P)[:6]:
        old='D' if n=='P6' else n
        rows=k.simulate(old)[0]
        ref=prior[prior.strategy==old].set_index('key')
        assert len(rows)==len(ref)
        stats=p.metrics(rows)
        matched=[z for z in rows if z['key'] in peaks.index]
        capture=100*sum(z['net'] for z in matched)/sum(peaks.loc[z['key'],'peak_net'] for z in matched)
        assert abs(capture-summary.loc[old,'capture'])<1e-5
        for field in ['net','mtm_dd','closed_dd','fees','nov','dec']:
            assert abs(stats[field]-summary.loc[old,field])<.005
        for z in rows:
            r=ref.loc[z['key']]
            assert z['net']==r.net and z['symbol']==r.symbol and str(z['exit'])==r.exit and z['quantity']==r.quantity
            assert abs(z['entryfee']+z['exitfee']-r.entryfee-r.exitfee)<.005
            audit.append(dict(portfolio=n,**z,previous=r.net,difference=z['net']-r.net,mtm=stats['mtm_dd'],capture=capture))
    save('baseline_reconciliation',audit)
    return audit

def confirms(buy,highs,closes,pct=40,n=5):
    if len(highs)<=n or len(closes)<=n: return False
    peak=max(highs)
    return bool(peak>=buy*(1+pct/100) and max(highs[-n:])<peak and closes[-1]<closes[-1-n])

def daily_hit(high,value,scale=1):
    return high>=10000*scale and high-value>=5000*scale

def eligible_stamp(exchange,now,boundary):
    return 0<=(now-exchange).total_seconds()<=2 and exchange>=boundary

def repeat_tick(old,new):
    return old is not None and (new==old or new[0]<old[0])

def usable(book):
    return bool(book.get('buy') and book.get('sell') and 0<book['buy'][0]['price']<=book['sell'][0]['price'])

def budget(cash,price,size,charges):
    return cash>=price*size+charges

def update_d(z,at,bar,aligned):
    if not bar:
        z['d_gap']=True
        return False
    highs=z.setdefault('d_highs',[])
    closes=z.setdefault('d_closes',[])
    if z.get('d_gap'): return False
    highs.append(bar['high'] if at-M>=v.stamp(z['entered']) else max(z['max'],bar['close']))
    closes.append(bar['close'])
    if max(highs)>=1.4*z['buy']: z.setdefault('d_activation',str(at))
    return aligned and confirms(z['buy'],highs,closes)

def new_accounts(old):
    return {n:dict(cash=x.get('cash',CASH),start=x.get('cash',CASH),positions={},peak=0,
             high=x.get('high',CASH),dd=x.get('dd',0),count=x.get('count',0),halt=False,realized=0,blocked={})
             for n in P for x in [old.get(n,{})]}

def connection_loss(state,when,start):
    if when>=start:
        state['invalid']=True
        for acc in state['accounts'].values():
            for z in acc['positions'].values(): z['d_gap']=True

def snapshot(db,state):
    db.execute('INSERT OR REPLACE INTO snapshot VALUES(1,?)',(json.dumps(state,default=str),))
    db.commit()

def signal_sell(z,reason,at):
    if z.get('action')=='sell': return False
    z.update(action='sell',reason=reason,signal=str(at),submitted=str(localnow()))
    return True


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
def _live(folder):
    import sqlite3,queue
    from kite_client import api_key,create_kite_client
    from kiteconnect import KiteTicker
    from instrument_universe import select_instruments
    from backtest_kingmaker import traditional_pivots
    frozen=json.loads((folder/'frozen_validation_manifest.json').read_text())
    today=localnow().date()
    if localnow().time()>=datetime.strptime('15:30','%H:%M').time(): raise ValueError('After session close')
    if today.isoformat()<=frozen['cutoff']: raise ValueError('Forward dates only')
    if frozen['source']!=p.digest(Path(__file__)) or frozen['parameters']!=P: raise ValueError('Version mismatch')
    for f,h in frozen['dependencies'].items():
        if not f.endswith('.csv') and p.digest(p.ROOT/f)!=h: raise ValueError('Dependency changed')
    db=sqlite3.connect(folder/'forward.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,stamp TEXT,kind TEXT,payload TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS snapshot(id INTEGER PRIMARY KEY,state TEXT)')
    def event(kind,**payload):
        db.execute('INSERT INTO events(stamp,kind,payload) VALUES(?,?,?)',(str(localnow()),kind,json.dumps(payload,default=str)))
    def commit():
        snapshot(db,state)
    previous=db.execute('SELECT state FROM snapshot WHERE id=1').fetchone()
    state=json.loads(previous[0]) if previous else {}
    if state.get('day')!=str(today):
        if any(x['positions'] for x in state.get('accounts',{}).values()): raise RuntimeError('Unreconciled prior positions')
        old=state.get('accounts',{})
        accounts=new_accounts(old)
        state=dict(day=str(today),accounts=accounts,bars={'NIFTY':[],'SENSEX':[]},invalid=False,done=False)
    if state['done']: raise ValueError('Session already closed')
    data=v.v.load_replay_data(p.DATA/'candles',v.p.DEFAULT_INSTRUMENT_MASTER,date(2026,12,21),today-timedelta(days=1))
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
    if last>start: connection_loss(state,last,start)
    if any(z['symbol'] not in tokens for acc in state['accounts'].values() for z in acc['positions'].values()):
        raise RuntimeError('Held contract outside current subscription')
    def request(name,z,reason,at):
        if not signal_sell(z,reason,at):
            event('simultaneous',strategy=name,reason=reason,winner=z['reason'])
            return
        event('intent',strategy=name,position=z)
    def force(at):
        for name,acc in state['accounts'].items():
            acc['halt']=True
            for idx,z in list(acc['positions'].items()):
                if z['qty']:
                    if z['action']!='sell': request(name,z,'squareoff',at)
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
                    z['d_gap']=True
                    valid=False
                    event('missing_option',strategy=name,symbol=z['symbol'])
                    continue
                mark+=z['booked']+(bar['close']-z['buy'])*z['qty']-z['fees']
                if name in ['P2','P3','P5']:
                    z['max']=max(z['max'],bar['high'] if at-M>=v.stamp(z['entered']) else bar['close'])
                    if at-v.stamp(z['entered'])>=180*M and bar['close']>z['buy']: z['armed']=True
                    if z['armed']: z['stop']=max(z['stop'],.8*z['max'])
                if idx in indicators and v.k.exit_reason(z['side'],indicators[idx]): request(name,z,'SuperTrend',at)
                if name in DSET and update_d(z,at,bar,idx in indicators): request(name,z,'D',at)
            if valid:
                acc['peak']=max(acc['peak'],mark)
                eq=acc['start']+mark
                acc['high']=max(acc['high'],eq)
                acc['dd']=max(acc['dd'],acc['high']-eq)
                event('minute',strategy=name,time=at,equity=eq,daily=mark,peak=acc['peak'],realized=acc['realized'],unrealized=mark-acc['realized'],drawdown=acc['high']-eq)
                if name in DAILY and daily_hit(acc['peak'],mark):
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
        if not eligible_stamp(exchange,localnow(),boundary): return
        price=float(tick.get('last_price') or 0)
        if price<=0: return
        book=tick.get('depth') or {}
        signature=(exchange,price,str(book))
        if repeat_tick(seen.get(token),signature): return
        seen[token]=signature
        bar=current.setdefault(token,dict(open=price,low=price,high=price,close=price))
        bar.update(low=min(price,bar['low']),high=max(price,bar['high']),close=price)
        item=meta[token]
        idx=item['index']
        if not usable(book): return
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
            if buy and not budget(acc['cash'],px,size,amount):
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
                if name in STOP: z['stop']=max(z['stop'],math.ceil((z['buy']-6000/(2*z['lot']))*20-1e-9)/20)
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
                if kind!='connected': connection_loss(state,now,start)
            if connected_now and now-last>timedelta(seconds=8) and now>=start:
                event('feed_timeout')
                connected_now=False
                connection_loss(state,now,start)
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



def rule_times(a,buy,i=0,pct=40,n=5):
    activation=next((j+1 for j in range(i,a.b) if a.high[j]>=buy*(1+pct/100)),None)
    if activation is None: return None,None
    j=next((int(j) for j in a.bars[5][0] if activation<=j<a.b and
            confirms(buy,a.high[i:j],a.close[i:j],pct,n)),None)
    return activation,j

def order(a,model,rule_d=False,pct=40,n=5,**kw):
    z=p.order(a,model,**kw)
    if rule_d:
        act,j=rule_times(a,z['buy'],z['i'],pct,n)
        z['d_confirm']=a.times[j] if j is not None else None
        z['d_activation']=a.times[act] if act is not None else None
        if j is not None:
            hit=min(j+kw.get('delay',0),len(a.times)-1)
            if hit==z['j']: z['tie']=z['reason']+'+D'
            if hit<z['j'] or (hit==z['j'] and z['raw']<a.open[hit]):
                p.close(z,hit,float(a.open[hit]),'D')
                z['stop']=None
    return z


def replay(model,mode='',limit=0,cash=CASH,subset=None,scale=1,**kw):
    days,starts,signals,lookup=p.days,p.starts,p.signals,p.lookup
    close=p.close
    MIN=M
    if 'money' in kw: kw['money']*=scale
    trades,events,breaches=[],[],[]
    balance=cash
    for d in days:
        active={}
        realized=high=0
        halted=False
        armed=None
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
                if high>=10000*scale and armed is None: armed=starts[d]+m*M
                if (mode=='A' and realized<=-limit) or (mode=='B' and mark<=-limit) or (mode=='C' and daily_hit(high,mark,scale)):
                    halted=True
                    for other in trades:
                        if other['day']==d and other['finish']==m: other['tie']=other['reason']+'+daily'
                    if mode!='A':
                        for z in active.values():
                            a=lookup[z['key']]
                            j=m-a.start
                            j=min(len(a.times)-1,j+kw.get('delay',0)+int(kw.get('missing',False)))
                            if j==z['j']: z['tie']=z['reason']+'+daily'
                            if j>z['j'] or (j==z['j'] and z['raw']>=a.open[j]):
                                realized+=z['net']
                                balance+=z['cost']+z['entryfee']+z['net']
                                continue
                            close(z,j,float(a.open[j]),'daily_'+mode)
                            z.update(stop=None,activation=z['activation'] if z['activation'] and z['activation']<=z['exit'] else None)
                            balance+=z['cost']+z['entryfee']+z['net']
                            realized+=z['net']
                        active.clear()
                    breaches.append(dict(day=d,armed=armed,time=starts[d]+MIN*m,mark=mark,realized=realized,high=high,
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
                events.append(dict(day=d,key=a.key,symbol=a.sym,decision=why or 'filled',cash=balance))
        assert not active
        if mode:
            for z in trades:
                if z['day']==d: z['daily_activation']=armed
    return trades,events,breaches



def run_one(name,**options):
    rows,events,breaches=replay(**P[name],**options)
    for z in rows:
        if z.get('d_activation') and z['d_activation']>z['exit']: z['d_activation']=None
        if z.get('d_confirm') and z['d_confirm']>z['exit']: z['d_confirm']=None
    return rows,events,breaches

def capture(rows):
    matched=[z for z in rows if z['key'] in peaks.index]
    ref=sum(peaks.loc[z['key'],'peak_net'] for z in matched)
    total=sum(z['net'] for z in matched)
    lag=np.array([z['minutes']-peaks.loc[z['key'],'peak_minute'] for z in matched])
    return dict(matched=len(matched),matched_net=total,reference=ref,capture=100*total/ref,giveback=ref-total,
        giveback_pct=100*(1-total/ref),mean_after=np.maximum(0,lag).mean(),median_after=np.median(np.maximum(0,lag)),
        before_pct=100*np.mean(lag<0),**{f'within_{i}':100*np.mean((lag>=0)&(lag<=i)) for i in [5,10,15,30]})

def attribution(left,right):
    x={z['key']:z for z in left}
    y={z['key']:z for z in right}
    added=[z for z in right if z['key'] not in x]
    missed=[z for z in left if z['key'] not in y]
    common=x.keys()&y.keys()
    changed=sum(y[key]['net']-x[key]['net'] for key in common)
    net=lambda rows:sum(z['net'] for z in rows)
    fees=lambda rows:sum(z['entryfee']+z['exitfee'] for z in rows)
    diff=net(right)-net(left)
    assert abs(diff-changed-net(added)+net(missed))<.001
    return dict(retained=len(common),missed=len(missed),missed_net=net(missed),additional=len(added),
        additional_wins=sum(z['net']>0 for z in added),additional_losses=sum(z['net']<0 for z in added),
        extra_net=net(added),changed_exit=changed,fee_delta=fees(right)-fees(left),delta=diff)

def details(runs):
    original=runs['P1'][0]
    base={z['key']:z for z in original}
    by={name:{z['key']:z for z in rows} for name,(rows,_,_) in runs.items()}
    drows=[]
    for key in sorted(set(base)|set(by['P6'])):
        x=base.get(key)
        y=by['P6'].get(key)
        z=y or x
        a=p.lookup[key]
        j=z['j']
        peak=int(a.high[:j].argmax())
        diff=(y or {}).get('net',0)-(x or {}).get('net',0)
        drows.append(dict(**z,month=a.e.month,expiry_day=z['dte']==0,matched=bool(x and y),
            original_exit=x['exit'] if x else None,original_sell=x['sell'] if x else None,original_net=x['net'] if x else None,
            d_net=y['net'] if y else None,delta=diff,protected=max(diff,0) if x and y else None,
            high=a.high[peak],peak=a.times[peak],surrender=k.net(z,a.high[peak])-z['net'],
            saved=a.b-j,missed_upside=max(0,max(a.high[j:a.b],default=z['raw'])-z['raw'])*a.q))
    df=pd.DataFrame(drows)
    assert abs(df.delta.sum()-28572.37)<.005
    save('rule_d_trade_analysis',df)
    groups=[]
    for field in ['all','month','index','side','expiry_day']:
        for val,g in df.assign(all='total').groupby(field):
            m=g[g.matched]
            hit=g[g.reason=='D']
            groups.append(dict(field=field,group=val,original=g.original_net.sum(),rule_d=g.d_net.sum(),difference=g.delta.sum(),
                activations=g.d_activation.count(),exits=len(hit),profitable=sum(hit.net>0),improved=sum(m.delta>0),
                worsened=sum(m.delta<0),unaffected=sum(m.delta==0),additional=g.original_net.isna().sum(),
                missed=g.d_net.isna().sum(),mean_delta=m.delta.mean(),median_delta=m.delta.median(),
                mean_saved=hit.saved.mean(),mean_surrender=hit.surrender.mean()))
    save('rule_d_monthly_analysis',groups)
    save('top_10_giveback_comparison',[dict(key=key,original_high=x.peak_net,original_giveback=x.giveback,
        **{n:by[n].get(key,{}).get('net') for n in P}) for key,x in peaks.nlargest(10,'giveback').iterrows()])
    stops,daylog,paired=[],[],[]
    for l,r in [('P6','P7'),('P6','P8'),('P7','P9'),('P8','P9'),('P5','P9')]:
        for day in p.days:
            left=[z for z in by[l].values() if z['day']==day]
            right=[z for z in by[r].values() if z['day']==day]
            paired.append(dict(left=l,right=r,day=day,**attribution(left,right)))
        if (l,r) not in [('P6','P7'),('P8','P9'),('P6','P8'),('P7','P9')]: continue
        for key in sorted(set(by[l])|set(by[r])):
            x=by[l].get(key)
            y=by[r].get(key)
            z=y or x
            a=p.lookup[key]
            before=(x or {}).get('net',0)
            after=(y or {}).get('net',0)
            row=dict(left=l,right=r,key=key,day=z['day'],reference=before,actual=after,change=after-before,
                additional=x is None,missed=y is None,reason=(y or {}).get('reason'),exit=(y or {}).get('exit'),
                other_exit=(x or {}).get('exit'),tie=(y or {}).get('tie'))
            if (l,r) in [('P6','P7'),('P8','P9')]:
                j=z['j']
                stop=bool(y and y['reason']=='protect')
                later=a.high[j+1:a.b]
                stops.append(dict(**row,stop=stop,overshoot=z['overshoot'],before_arm=stop and not z.get('d_activation'),
                    later_arm=stop and max(later,default=0)>=1.4*z['buy'],recovered=stop and max(a.close[j:a.b],default=0)>z['buy'],
                    lost_big_win=stop and before>=10000,avoided=max(0,min(0,after)-min(0,before)),sacrificed=max(0,before-after),
                    reentry_loss=-min(0,after) if not x else 0))
            else:
                arm,hit=rule_times(a,z['buy'])
                t=a.times[hit] if hit is not None else None
                breach=next((q for q in runs[r][2] if q['day']==a.day),{})
                da=breach.get('armed',z.get('daily_activation'))
                trigger=breach.get('time')
                daylog.append(dict(**row,daily_arm=da,daily_exit=trigger,unrestricted_d_arm=a.times[arm] if arm else None,
                    unrestricted_d_exit=t,daily_armed_first=bool(da and (not arm or da<a.times[arm])),
                    d_first=bool(t and (not trigger or t<trigger)),simultaneous=bool(t and trigger==t),
                    prevented_profit=max(0,before) if not y else 0,prevented_loss=-min(0,before) if not y else 0))
    save('protective_stop_interaction',stops)
    save('daily_protection_interaction',daylog)
    save('paired_interactions',paired)
    return df,pd.DataFrame(paired)


def capacity(volume,rate,lot,want):
    return min(want,lot*int(rate*volume/lot))
def init_bars():
    for a in p.pool:
        a.candles={v.stamp(row['timestamp']):row for row in a.chain}
        a.eod={field:np.array([float(a.candles.get(a.e+i*M,{}).get(field) or np.nan)
            for i in range(375-a.start)]) for field in ('open','close','volume','low')}


def liquidity(name,rate,r=.0025,delay=0):
    """Orders rest through a minute. Size is capped at completion and priced at the close."""
    carry=resting=True
    outstanding=[]
    fees=0
    trades,events=[],[]
    curve=[]
    balance=CASH
    cumulative=0
    unresolved=0
    daily=name in DAILY
    for day in p.days:
        active={}
        blocked={}
        high=realized=0
        halt=False
        for m in range(375):
            now=p.starts[day]+M*m
            prior=realized
            for z in active.values():
                a=z['a']
                if z['q']:
                    prior+=(a.eod['close'][m-a.start-1]-z['buy'])*z['q']-z['fee']+z['booked']
            high=max(high,prior)
            if daily and daily_hit(high,prior): halt=True
            gone=set()
            def fill(z,buy):
                nonlocal balance,fees
                a=z['a']
                j=m-a.start
                lot=a.q//2
                want=a.q-z['q'] if buy else z['q']
                volume=a.eod['volume'][j]
                if m-z['request']<delay: return
                if not np.isfinite(volume): volume=0
                q=capacity(volume,rate,lot,want)
                price=v.p._slippage_price(float(a.eod['close'][j]),r,is_buy=buy)
                fee=v.fee(a.idx,price,q,buy) if q else 0
                if buy and price*q+fee>balance: q=0
                events.append(dict(strategy=name,cap=rate,carry=carry,resting=resting,key=a.key,time=now,execution_at=(now+M if resting else now) if q else None,side='buy' if buy else 'sell',
                    requested=want,capacity_volume=volume,observed_volume=volume,fee=fee if q else 0,scenario_delay=delay,slip=r,filled=q,remaining=want-q,price=price if q else None,
                    reason=z['reason'],delay=m-z['request']))
                if not q: return
                fees+=fee
                assert q<=rate*volume and q%lot==0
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
                    if z['q'] and not why:
                        i=z['start']-a.start
                        if name in ('P2','P3','P5'):
                            if j-i>=180 and a.close[j-1]>z['buy']: z['armed']=True
                            if z['armed']: z['stop']=max(z['stop'],.8*max(a.high[i:j]))
                            if name in STOP:
                                z['stop']=max(z['stop'],math.ceil((z['buy']-6000/a.q)/a.tick-1e-9)*a.tick)
                            if z['hit'] or a.open[j]<=z['stop']: why='stop'
                        if name in STOP and (z['hit'] or a.eod['open'][j]<=z['stop']): why='stop'
                        if name in DSET and j<a.b and j in a.bars[5][0] and confirms(z['buy'],a.high[i:j],a.close[i:j]): why='D'
                    if why: z.update(reason=why,request=m)
                if z['reason']:
                    if z['q']: fill(z,False)
                    if not z['q']:
                        if z['size']:
                            profit=round(z['booked']-z['fee'],2)
                            realized+=profit
                            blocked[idx]=m+1
                            trades.append(dict(key=a.key,entry=a.times[z['start']-a.start],exit=now+M if resting else now,net=profit,day=day,size=z['size']))
                        gone.add(idx)
                        del active[idx]
            for a in p.signals[day,m]:
                if halt or a.idx in active or a.idx in gone or m<=blocked.get(a.idx,-1): continue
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
                mtm+=z['booked']+(a.eod['close'][j]-z['buy'])*z['q']-z['fee']
                if name in STOP:
                    z['stop']=max(z['stop'],math.ceil((z['buy']-6000/a.q)/a.tick-1e-9)*a.tick)
                if z['start']<=m and a.eod['low'][j]<=z['stop']: z['hit']=True

            curve.append(cumulative+mtm)
        for z in active.values():
            if z['q']:
                a=z['a']
                outstanding.append(dict(portfolio=name,day=day,cap=rate,delay=delay,key=a.key,remaining=z['q'],
                    last_mark=a.eod['close'][-1],value=z['q']*a.eod['close'][-1],reason=z['reason']))
        unresolved+=sum(z['q'] for z in active.values())
        cumulative+=mtm
        balance=CASH+cumulative
    metric=v.aggregate(trades) if trades else {}
    assert np.isfinite(cumulative)
    metric['closed_only_net']=metric.pop('net',0)
    value=sum(e['value'] for e in outstanding)
    return dict(strategy=name,cap=rate,delay=delay,slip=r,fees=fees,completed=len(trades),unresolved=unresolved,
        partial=sum(0<e['filled']<e['requested'] for e in events),failed=sum(e['filled']==0 for e in events),
        late=sum(e['filled']>0 and e['time'].time()>=v.k.FORCE_EXIT_TIME for e in events),
        unresolved_value=value,haircut10=cumulative-.1*value,writeoff=cumulative-value,
        supported_net=cumulative if not unresolved else None,marked_change=cumulative,marked_end=curve[-1],mtm_dd=v.dd(np.array(curve)).max(),
        pending_entries=sum(e['side']=='buy' and e['remaining']>0 for e in events),
        max_exit_delay=max((e['delay'] for e in events if e['side']=='sell'),default=0),**metric),events,outstanding



def risk(runs):
    capital,scenarios,liq,events,unfilled,audit,slips,delays=[],[],[],[],[],[],[],[]
    for n,(rows,_,_) in runs.items():
        base=sum(z['net'] for z in rows)
        for z in rows:
            a=p.lookup[z['key']]
            for side,j in [('entry',0),('exit',z['j'])]:
                vol=a.volume[j]
                last=a.close[j-1] if j else a.quote
                gap=100*(a.open[j]/last-1)
                audit.append(dict(portfolio=n,side=side,time=a.times[j],key=a.key,volume=vol,qty=a.q,
                    zero=vol==0,exceeds=a.q>vol,stale_proxy=vol==0 and a.high[j]==a.low[j]==last,
                    gap_pct=gap,large_gap=abs(gap)>=5,missing=a.times[j] not in a.candles,
                    missing_contract=not (a.sym and a.expiry and a.strike and a.q>0),
                    outside=not (v.k.ENTRY_START<=a.times[j].time()<v.k.ENTRY_CUTOFF if side=='entry' else a.times[j].time()<=v.k.FORCE_EXIT_TIME)))
        for cap,r,delay in [(.05,.0025,0),(.10,.0025,0),(.20,.0025,0),(.1,.005,1)]:
            result,ev,u=liquidity(n,cap,r,delay)
            result['retained']=100*result['supported_net']/base if not u else None
            liq.append(result)
            events.extend(ev)
            unfilled.extend(u)
        for target,settings in [(slips,[(r,0) for r in [.001,.0025,.005,.0075,.01,.015]]),(delays,[(.0025,i) for i in range(3)])]:
            for r,delay in settings:
                sample=run_one(n,r=r,delay=delay)[0]
                metric=p.metrics(sample)
                target.append(dict(strategy=n,slip=r,delay=delay,**metric,retained=100*metric['net']/base,
                    failed=0,partial=0,unresolved=0))
        for lots,scale in [(2,1),(1,1),(1,.5)]:
            tag=dict(strategy=n,lots=lots,threshold_multiplier=scale)
            full=run_one(n,lots=lots,scale=scale)[0]
            stats=p.metrics(full)
            required=stats['required']
            # Confirm the cash floor under chronological release ordering.
            def same(c):
                trial=run_one(n,lots=lots,scale=scale,cash=c)[0]
                return [z['key'] for z in trial]==[z['key'] for z in full]
            if not same(required):
                lo,hi=round(required*100),CASH*100
                while hi-lo>1:
                    mid=(hi+lo)//2
                    if same(mid/100): hi=mid
                    else: lo=mid
                required=hi/100
            stats['required']=required
            capital.append(dict(**tag,**stats,max_purchase=max(z['cost'] for z in full)))
            for cash in p.CASH:
                sample,ev,_=run_one(n,lots=lots,scale=scale,cash=cash)
                m=p.metrics(sample,cash)
                scenarios.append(dict(**tag,cash=cash,**m,full_required=required,lowest_cash=min([cash]+[e['cash'] for e in ev]),
                    max_purchase=max([0]+[z['cost'] for z in sample]),rejected=sum(e['decision']=='cash' for e in ev),
                    all_entries=[z['key'] for z in sample]==[z['key'] for z in full]))
    for file,data in [('capital_requirement_analysis',capital),('one_lot_vs_two_lots',scenarios),('liquidity_audit',audit),
                      ('partial_fill_analysis',events),('execution_models',liq),('slippage_sensitivity',slips),('execution_delay_results',delays)]:
        save(file,data)
    save('unresolved_exits',pd.DataFrame(unfilled,columns='portfolio day cap delay key remaining last_mark value reason'.split()))
    return tuple(map(pd.DataFrame,(liq,slips,delays,capital,scenarios)))

def stability():
    orig=v.daily(run_one('P1')[0],p.days)
    primary=v.daily(run_one('P6')[0],p.days)
    rows=[]
    for pct,n in [(pct,5) for pct in [30,35,40,45,50]]+[(40,n) for n in [3,4,6,7]]:
        trades=run_one('P6',pct=pct,n=n)[0]
        daily=v.daily(trades,p.days)
        diff=daily-orig
        rows.append(dict(pct=pct,minutes=n,**p.metrics(trades),**capture(trades),
            activated=sum(bool(z['d_activation']) for z in trades),exits=sum(z['reason']=='D' for z in trades),
            affected=sum(abs(diff)>.005),different_from_primary=sum(abs(daily-primary)>.005),
            ex_best=daily.sum()-daily[diff.argmax()],delta_ex_best=diff.sum()-diff.max()))
    save('rule_d_parameter_stability',rows)
    return pd.DataFrame(rows)

def aggregate(runs,execution):
    liq,slips,delays,capital,scenarios=execution
    board,con,days,month,mc,rob,captures,attributions=[],[],[],[],[],[],[],[]
    baseline=runs['P1'][0]
    base=v.daily(baseline,p.days)
    draws=np.random.default_rng(p.SEED).integers(len(base),size=(10000,len(base)))
    for n,(rows,ev,breaches) in runs.items():
        x=p.path(rows)
        stats=p.metrics(rows)
        ep=p.episodes(rows,x,CASH)
        d=v.daily(rows,p.days)
        diff=d-base
        best=np.sort(diff)[::-1]
        net=stats['net']
        ci=np.quantile(diff[draws].sum(axis=1),[.025,.975])
        s,_=p.mc(n,rows,'day_blocks')
        mc.append(s)
        for j,day in enumerate(p.days):
            days.append(dict(strategy=n,day=day,net=d[j],baseline=base[j],delta=diff[j],ex_day=net-d[j],
                delta_ex_day=diff.sum()-diff[j],trades=sum(z['day']==day for z in rows)))
        for m in [11,12]:
            sample=[z for z in rows if z['entry'].month==m]
            month.append(dict(strategy=n,month=m,**p.metrics(sample)))
        minus=dict(strategy=n,improvement=diff.sum(),best_delta_day=p.days[diff.argmax()],outperform=sum(diff>.005),
            underperform=sum(diff<-.005),median_delta=np.median(diff),worst_delta=min(diff),
            ex_dec8=net-d[p.days.index('2026-12-08')],ex_dec17=net-d[p.days.index('2026-12-17')],
            ex_both=net-sum(d[p.days.index(i)] for i in ['2026-12-08','2026-12-17']))
        for j in [1,2,3]:
            minus[f'ex_top{j}_days']=net-sum(sorted(d,reverse=True)[:j])
            minus[f'ex_top{j}_wins']=net-sum(sorted((z['net'] for z in rows),reverse=True)[:j])
            minus[f'top{j}_share']=100*sum(best[:j])/diff.sum() if n!='P1' else None
            minus[f'ex_top{j}_delta']=diff.sum()-sum(best[:j])
        con.append(minus)
        attr=attribution(baseline,rows)
        attributions.append(dict(strategy=n,**attr))
        cap=capture(rows)
        captures.append(dict(strategy=n,**cap,extra_net=attr['extra_net'],missed=attr['missed']))
        study=dict(strategy=n,ci_lower=ci[0],ci_upper=ci[1],max_underwater=max(a['underwater'] for a in ep),
            max_recovery=max(a['recovery_minutes'] or 0 for a in ep),worst_two=min(np.convolve(d,np.ones(2),'valid')),
            worst_five=min(np.convolve(d,np.ones(5),'valid')),intratrade_loss=min((min(p.lookup[z['key']].low[:z['j']],default=z['buy'])-z['buy'])*z['quantity']-z['entryfee'] for z in rows),
            minutes_exposed=sum(x['capital']>0),utilization=stats['capital_peak']/CASH,**stats)
        rob.append(study)
        ls=liq[(liq.strategy==n)&(liq.cap==.1)]
        primary=ls[ls.delay==0].iloc[0]
        combined=ls[ls.delay==1].iloc[0]
        def stress(f,col,val): return f[(f.strategy==n)&(f[col]==val)].net.iloc[0]
        durations=[z['minutes'] for z in rows]
        row=dict(**study,name=names[n],gross=sum((z['sell']-z['buy'])*z['quantity'] for z in rows),
            mean_minutes=np.mean(durations),median_minutes=np.median(durations),**cap,**attr,
            partial=primary.partial,unresolved=primary.unresolved,liq10=primary.supported_net,combined=combined.supported_net,
            ex_best=minus['ex_top1_days'],ex_dec17=minus['ex_dec17'],slip05=stress(slips,'slip',.005),
            slip1=stress(slips,'slip',.01),delay1=stress(delays,'delay',1),dd95=s[s['quantile']==.95].drawdown.iloc[0],
            best_day_share=max(d)/net,month_floor=min(stats['nov'],stats['dec']))
        row['resilience']=min(row['slip1'],row['delay1'],row['combined'])/net if pd.notna(row['combined']) else None
        board.append(row)
        print(n,round(net,2),flush=True)
    for name,data in [('portfolio_daily_pnl',days),('portfolio_monthly_pnl',month),('portfolio_exit_attribution',attributions),
                      ('peak_capture_comparison',captures),('rule_d_improvement_concentration',con),('robustness_analysis',rob),
                      ('monte_carlo_summary',pd.concat(mc))]: save(name,data)
    f=pd.DataFrame(board).set_index('strategy',drop=False)
    save('nine_portfolio_leaderboard',f)
    ranks=[]
    for key in ['net','mtm_dd','largest_loss','capture','ratio','month_floor','resilience','best_day_share']:
        for j,(n,z) in enumerate(f.dropna(subset=[key]).sort_values(key,ascending=key in ['mtm_dd','best_day_share']).iterrows()):
            ranks.append(dict(metric=key,rank=j+1,strategy=n,value=z[key],model='baseline' if key!='resilience' else 'stress'))
    save('rankings',ranks)
    checks=pd.DataFrame(dict(strategy=f.strategy,profit=f.net>150000,drawdown=f.mtm_dd<25000,loss=f.largest_loss>-7500,
        factor=f.pf>3,capture=f.capture>40,ratio=f.ratio>6,months=f.month_floor>0,ex_best=f.ex_best>0,
        slippage=f.slip1>0,resolved=liq.groupby('strategy').unresolved.sum()==0))
    save('benchmark_checks',checks)
    return f,pd.DataFrame(days),pd.DataFrame(con),pd.concat(mc),checks


def research(data):
    k.setup(data)
    init_bars()
    audit=reconcile()
    runs={n:run_one(n) for n in P}
    for name in list(P)[:6]:
        assert [(z['key'],z['exit'],z['net']) for z in runs[name][0]]==[(z['key'],z['exit'],z['net']) for z in audit if z['portfolio']==name]
    save('portfolio_trade_details',[dict(strategy=n,**z) for n,r in runs.items() for z in r[0]])
    save('entry_decisions',[dict(strategy=n,**z) for n,r in runs.items() for z in r[1]])
    save('daily_shutdowns',[dict(strategy=n,**z) for n,r in runs.items() for z in r[2]])
    info=details(runs)
    stab=stability()
    execution=risk(runs)
    result=aggregate(runs,execution)
    return runs,info,stab,execution,result

def live(folder):
    # Single writer, concurrent read-only status/export. OS releases on interruption.
    with (folder/'writer.lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _live(folder)

def monitor(folder,export=False):
    file=folder/'forward.sqlite'
    if not file.exists():
        print('No fresh session recorded.')
        return
    with sqlite3.connect(file.as_uri()+'?mode=ro',uri=True) as db:
        state=json.loads(db.execute('SELECT state FROM snapshot WHERE id=1').fetchone()[0])
        print('Session',state['day'],'closed',state['done'],'invalid',state['invalid'])
        for n,a in state['accounts'].items():
            print(n,'cash',round(a['cash'],2),'realized',round(a['realized'],2),'DD',round(a['dd'],2),'trades',a['count'],
                  [(z['symbol'],z['qty'],z['action']) for z in a['positions'].values()])
        if not export: return
        out=folder/localnow().strftime('paper_%Y%m%d_%H%M%S')
        out.mkdir()
        logs=[dict(id=i,logged=t,kind=kind,**json.loads(payload)) for i,t,kind,payload in db.execute('SELECT * FROM events ORDER BY id')]
        for kind in ['minute','fill','trade','intent','rejected','reconciliation']:
            pd.DataFrame([z for z in logs if z['kind']==kind]).to_csv(out/(kind+'.csv'),index=False)
        rec=pd.DataFrame([z for z in logs if z['kind']=='reconciliation' and z['balanced'] and not z['invalid']])
        if len(rec):
            paired=rec.pivot(index='day',columns='strategy',values='net').reindex(columns=list(P)).dropna()
            paired['P6_minus_P1']=paired.P6-paired.P1
            paired['P7_minus_P6']=paired.P7-paired.P6
            paired.to_csv(out/'paired_daily.csv')
        print(out)

def offline_runner_test():
    """Synthetic restored positions and queued quote events. No real Kite client."""
    import tempfile,queue,types
    from unittest.mock import patch
    moment=datetime(2031,1,2,15,20)
    now=[moment]
    accounts=new_accounts({})
    for a in accounts.values():
        a['cash']-=4000
        a['positions']['NIFTY']=dict(symbol='TEST',qty=40,lot=20,buy=100,action='hold',fees=0,booked=0,
                                      stop=0,side='CE',max=100,entered=str(moment-M))
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        folder=Path(td)
        (folder/'frozen_validation_manifest.json').write_text(json.dumps(manifest()))
        db=sqlite3.connect(folder/'forward.sqlite')
        db.execute('CREATE TABLE snapshot(id INTEGER PRIMARY KEY,state TEXT)')
        snapshot(db,dict(day=str(moment.date()),accounts=accounts,done=False,invalid=False,bars={'NIFTY':[],'SENSEX':[]}))
        db.close()
        class Feed:
            MODE_FULL=1
            def __init__(self,*args): pass
            def subscribe(self,*args): pass
            def set_mode(self,*args): pass
            def close(self): pass
            def connect(self,threaded):
                self.on_connect(self,None)
                self.on_close(self,100,'test')
                self.on_reconnect(self,1)
                self.on_connect(self,None)
                for offset in [0,0,1]:
                    tick=dict(instrument_token=3,exchange_timestamp=moment,last_price=100,
                        depth=dict(buy=[dict(price=99-offset,quantity=20)],sell=[dict(price=101,quantity=40)]))
                    self.on_ticks(self,[tick])
        universe=SimpleNamespace(metadata={1:dict(symbol='NIFTY',index='NIFTY'),2:dict(symbol='SENSEX',index='SENSEX'),
                                             3:dict(symbol='TEST',index='NIFTY')})
        prior=moment.date()-timedelta(days=1)
        data=SimpleNamespace(sessions=[(prior,None,True)],index_bars={(idx,prior):[] for idx in ['NIFTY','SENSEX']})
        clients=dict(kite_client=SimpleNamespace(api_key=lambda:None,create_kite_client=lambda:SimpleNamespace(access_token=None)),
            kiteconnect=SimpleNamespace(KiteTicker=Feed),instrument_universe=SimpleNamespace(select_instruments=lambda *args:universe),
            backtest_kingmaker=SimpleNamespace(traditional_pivots=lambda x:(0,1,2)))
        class Guard(queue.Queue):
            def get(self,*args,**kw):
                if self.empty(): raise RuntimeError('All synthetic ticks exhausted before reconciliation')
                return super().get(*args,**kw)
        with patch.dict(sys.modules,clients),patch.object(sys.modules[__name__],'localnow',return_value=moment),patch.object(queue,'Queue',Guard),patch.object(v.v,'load_replay_data',return_value=data),patch.object(v.p,'build_market_data',return_value=SimpleNamespace(ordered_bars=[])):
            _live(folder)
        db=sqlite3.connect(folder/'forward.sqlite')
        rec=[json.loads(row[0]) for row in db.execute("SELECT payload FROM events WHERE kind='reconciliation'")]
        fills=[json.loads(row[0]) for row in db.execute("SELECT payload FROM events WHERE kind='fill'")]
        db.close()
        return len(rec)==9 and all(r['balanced'] and not r['open'] and r['invalid'] for r in rec) and len(fills)==18 and sum(r['remaining']>0 for r in fills)==9

def test_runner(folder):
    tests=[]
    def check(label,fn):
        try:
            ok=bool(fn())
            message='' if ok else 'condition false'
        except Exception as exc:
            ok=False
            message=f'{type(exc).__name__} {exc}'
        tests.append(dict(test=label,passed=ok,detail=message))
    t=datetime(2026,1,1,9,20)
    c=[135,134,132,130,126,120]
    h=[140,139,138,136,135,134]
    check('activation exactly 40%',lambda: confirms(100,h,c))
    check('high, not close; threshold below fails',lambda:not confirms(100,[139]*6,c))
    check('five completed bars after high',lambda:not confirms(100,h[:5],c[:5]) and confirms(100,h,c))
    check('new high resets',lambda:not confirms(100,h+[141],c+[119]))
    check('equal high resets',lambda:not confirms(100,h+[140],c+[119]))
    check('fresh five bars after reset',lambda:confirms(100,h+[141]+[138]*5,c+[126]+[119]*5))
    check('flat confirmation fails',lambda:not confirms(100,h,[120]*6))
    check('slipped buy moves gate',lambda:not confirms(100.25,h,c))
    check('gate permanent',lambda:confirms(100,h+[105]*10,c+list(range(110,100,-1))))
    check('activation bar cannot itself confirm',lambda:not confirms(100,[100]*6+[140],c+[119]))
    check('missing candle disables D',lambda:not update_d({},t,None,True))
    z=dict(entered=str(t-M),buy=100,max=100)
    for i in range(5): update_d(z,t+i*M,dict(high=h[i],close=c[i]),False)
    check('completed boundary only',lambda:not update_d(z,t+5*M,dict(high=134,close=120),False) and update_d(z,t+6*M,dict(high=130,close=110),True))
    a=SimpleNamespace(e=t,idx='NIFTY',q=100,tick=.05,b=12,open=np.array([100.]*10+[111.,110.,108.]),
        high=np.array(h+[130]*7),low=np.array([99.]*13),close=np.array(c+[110]*7),
        times=[t+i*M for i in range(13)],bars={5:([5,10],None,None)},volume=[1000]*13,
        day=str(t.date()),key='test',sym='TEST',side='CE',strike=10,expiry='2026-01-05',start=5,tick_source='fixture')
    from unittest.mock import patch
    with patch.object(p,'lookup',{'test':a},create=True):
        check('next eligible open and original base',lambda:order(a,p.A,rule_d=True,r=0)['raw']==111)
        a.low[3]=35
        check('6000 protective stop',lambda:order(a,p.A,rule_d=True,money=6000,r=0)['raw']==40)
        a.open[3]=30
        check('gap through stop',lambda:order(a,p.A,money=6000,r=0)['raw']==30)
        a.low[3]=99
        a.open[3]=100
        a.b=5
        check('original exit first',lambda:order(a,p.A,rule_d=True,r=0)['reason']=='SuperTrend')
        a.b=12
        b=SimpleNamespace(**dict(vars(a),key='second',start=20,times=[x+15*M for x in a.times]))
        p.lookup['second']=b
        with patch.object(p,'days',[a.day],create=True),patch.object(p,'starts',{a.day:t-5*M},create=True),patch.object(p,'signals',defaultdict(list,{(a.day,5):[a],(a.day,15):[a],(a.day,20):[b]}),create=True):
            check('no same-bar reentry, later signals allowed',lambda:[e['decision'] for e in run_one('P6',r=0)[1]]==['filled','occupied','filled'])
            check('cash rejection',lambda:not run_one('P1',cash=1)[0])
            a.close[0:2]=[200,150]
            check('daily shutdown following liquidation',lambda:[e['decision'] for e in run_one('P4',r=0,cost=0)[1]]==['filled','daily','daily'])
    check('activation 10000 and giveback 5000',lambda:daily_hit(10000,5000) and not daily_hit(9999,0) and not daily_hit(10000,5001))
    state={}
    check('simultaneous exits deduplicated',lambda:signal_sell(state,'D',t) and not signal_sell(state,'stop',t) and state['reason']=='D')
    book={'sell':[dict(price=100,quantity=25)],'buy':[dict(price=99,quantity=40)]}
    check('partial lot depth',lambda:depth_fill(book,40,20,True)==(20,100))
    check('zero volume',lambda:capacity(0,.2,20,40)==0)
    check('absent depth',lambda:not usable({}) and not usable({'buy':[]}))
    check('stale and future quotes',lambda:not eligible_stamp(t,t+M,t) and not eligible_stamp(t+M,t,t))
    check('insufficient ask cash',lambda:not budget(2000,100,20,5))
    check('duplicate tick',lambda:repeat_tick((t,100),(t,100)))
    state=dict(accounts=new_accounts({}),invalid=False)
    connection_loss(state,t,t)
    check('disconnection',lambda:state['invalid'])
    accounts=state['accounts']
    accounts['P1']['positions']['X']=dict(qty=40)
    accounts['P2']['positions']['X']=dict(qty=20,action='buy')
    db=sqlite3.connect(':memory:')
    db.execute('CREATE TABLE snapshot(id INTEGER PRIMARY KEY,state TEXT)')
    snapshot(db,state)
    recovered=json.loads(db.execute('SELECT state FROM snapshot').fetchone()[0])['accounts']
    db.close()
    check('restore open position',lambda:recovered['P1']['positions']['X']['qty']==40)
    check('restore partial position',lambda:recovered['P2']['positions']['X']==dict(qty=20,action='buy'))
    accounts['P1'].update(halt=True,peak=15000,cash=50000)
    check('daily reset carries cash',lambda:new_accounts(accounts)['P1']['cash']==50000 and not new_accounts(accounts)['P1']['halt'])
    check('independent nine accounts',lambda:len(accounts)==9 and all(x['cash']==CASH for n,x in accounts.items() if n!='P1'))
    check('reconnect, 15:20 square-off, partial fills, restart, EOD balance',offline_runner_test)
    check('no broker order calls',lambda:not any(isinstance(n,ast.Attribute) and n.attr in ['place_order','modify_order','cancel_order','place_gtt','place_basket'] for n in ast.walk(ast.parse(SOURCE.read_text(encoding='utf-8-sig')))))
    frame=pd.DataFrame(tests)
    frame.to_csv(folder/'paper_runner_test_results.csv',index=False)
    print('Tests',frame.passed.sum(),'passed',len(frame)-frame.passed.sum(),'failed',flush=True)
    if not frame.passed.all(): raise AssertionError(frame[~frame.passed].to_string(index=False))
    return len(frame)


def visuals(runs,stab,execution,report):
    f,daily,con,mc,checks=report
    liq,slips,delays,capital,sc=execution
    k.OUT=OUT
    (OUT/'charts').mkdir()
    paths={n:p.path(z[0]) for n,z in runs.items()}
    def plot(name,title,items):
        # Split into panels for legibility on common axes.
        if len(items)<=5:
            k.chart(name,title,items)
            return
        content=[]
        for j,group in enumerate([list(items)[:5],list(items)[5:]]):
            k.chart(name,title,{key:items[key] for key in group})
            svg=(OUT/'charts'/(name+'.svg')).read_text()
            content.append(svg.replace('<svg ',f'<svg y="{j*540}" ',1))
        (OUT/'charts'/(name+'.svg')).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="1080">'+''.join(content)+'</svg>')
    for field in ['equity','drawdown']:
        plot(field,'MTM '+field+' in INR by archived minute',{n:(range(len(p.clock)),x[field]) for n,x in paths.items()})
    for key,title in [('capture','Matched capture %'),('largest_loss','Largest realized loss INR')]:
        plot(key,title+' by portfolio number',{key:(range(1,10),f[key])})
    plot('monthly','Monthly profit INR by portfolio number',{m:(range(1,10),f[m]) for m in ['nov','dec']})
    for n,column,other,value in [('threshold','pct','minutes',5),('confirmation','minutes','pct',40)]:
        g=stab[stab[other]==value].sort_values(column)
        plot(n,'Rule D net INR vs '+column,{'Sensitivity':(g[column],g.net)})
    for key,df,x,y,label in [('slip',slips,'slip','net','Net vs per-side slippage fraction'),('delay',delays,'delay','net','Net vs additional minutes'),
        ('liquidity',liq[liq.delay==0].dropna(subset=['supported_net']),'cap','supported_net','Completed net vs participation fraction'),
        ('monte_carlo',mc,'quantile','drawdown','Block-resampled drawdown vs quantile')]:
        plot(key,label,{n:(g[x],g[y]) for n,g in df.groupby('strategy')})
    plot('concentration','Daily change vs original in INR by session ordinal',{n:(range(1,len(g)+1),g.delta) for n,g in daily.groupby('strategy')})
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="600" font-family="Segoe UI" fill="#143651"><rect width="100%" height="100%" fill="white"/><text x="45" y="40" font-size="24">Net INR vs MTM drawdown INR</text>']
    for i in range(6):
        svg.append(f'<text x="25" y="{510-i*82}">{130000+i*8000}</text><path d="M105 {505-i*82}h935" stroke="#ddd"/><text x="{90+i*174}" y="550">{20000+i*5000}</text>')
    for n,z in f.iterrows():
        x=105+(z.mtm_dd-20000)*174/5000
        y=505-(z.net-130000)*82/8000
        svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#0a8a83"/><text x="{x+9}" y="{y}">{n}</text>')
    (OUT/'charts/risk.svg').write_text(''.join(svg)+'</svg>')
    for z in [q for q in runs['P6'][0] if q['reason']=='D'][:3]:
        a=p.lookup[z['key']]
        j=z['j']
        i=a.times.index(z['d_activation'])
        plot('example_'+a.sym+'_'+a.day,a.sym+' premium vs minutes after entry',
            {'Open':(range(a.b+1),a.open[:a.b+1]),'Completed high':(range(1,a.b+1),a.highs[:a.b]),
             '40% activation':([i],[a.highs[i-1]]),'Rule D exit':([j],[z['sell']])})

def docs(count):
    root='data\\'+OUT.name
    cmd='.\\.venv\\Scripts\\python.exe -B .\\kingmaker_phase5_combination_research.py'
    instructions=f"""# Phase 5 paper operations

PowerShell commands use the existing virtual environment. Rerunning history creates a new timestamped folder. Use the same frozen folder for the full validation cohort.

    Set-Location C:\\scalping-assistant
    # Historical research
    {cmd}
    # Functional tests only
    {cmd} --test
    # Start before 09:15 IST with an existing authenticated Kite market-data session
    {cmd} --live .\\{root}
    # Read status in another terminal
    {cmd} --status .\\{root}
    # Export a timestamped end-of-day snapshot
    {cmd} --export .\\{root}
    # After interruption, restart against the SAME directory
    {cmd} --live .\\{root}

One writer per folder. {root}\\forward.sqlite contains the append-only event log and transactional state snapshot. Keep WAL and lock files intact. Exports under paper_YYYYMMDD_HHMMSS include trades, minute marks, reconciliation, fills and paired daily logs. Trade checkpoints 25, 50, 75 and 100 are monitoring events only. P6 versus P1 and P7 versus P6 are primary.

Use the existing market-data login, IST clock and prior complete archive files in data/candles. After a connection gap the runner resubscribes, preserves positions, invalidates the session and disables new entries. A broken Rule D window is disabled. Stops, original reversals and mandatory liquidation remain monitored. Restart restores committed state. Unresolved positions prevent a fresh session. Review the ledger rather than clearing it.

Each account starts with ₹300,000 paper cash. Fills walk ask/bid depth in whole lots. Quotes older than two seconds are ignored. Each partial fill incurs charges. Entry remainder expires after one minute. Sales await depth through 15:20 liquidation until 15:30. Quote fills use actual depth differences from top of book instead of fixed historical slippage.

{count} offline checks passed. No fresh authenticated market verification. The program has no broker order submission path.
"""
    (OUT/'PAPER_FORWARD_PHASE5.md').write_text(instructions,encoding='utf8')
    return instructions

def final_report(results,count):
    runs,(drows,pairs),stab,execution,report=results
    f,daily,con,mc,checks=report
    liq,slips,delays,capital,sc=execution
    tab=lambda df,cols:v.table(df,cols.split())
    changes=drows[drows.delta.abs()>.005].sort_values('entry')
    scenarios=sc[(sc.lots==2)&sc.cash.isin([20000,50000,100000])]
    balances=capital.pivot(index='strategy',columns=['lots','threshold_multiplier'],values='required').sort_index(axis=1)
    balances.columns=['one_scaled','one_fixed','two']
    balances=balances.reset_index()
    d6=f.loc['P6']
    c6=con[con.strategy=='P6'].iloc[0]
    agg=pairs.groupby(['left','right'])[['changed_exit','extra_net','missed_net','delta']].sum().reset_index()
    stress=liq[liq.delay==0].pivot(index='strategy',columns='cap',values='supported_net').reset_index()
    stress.columns=['strategy','cap5','cap10','cap20']
    stress['combined']=f.combined.to_numpy()
    notes="""# Rule D source and execution audit

Phase 4 candidate() walks the 09:15-aligned completed five-minute spot boundaries. For elapsed index j and entry index i it uses the maximum option high over [i,j), including all completed one-minute bars since the executed buy. The threshold is high >= 1.4 times the four-decimal slipped entry. Once reached it remains reached for that position. The activation high candle cannot also supply the five lower highs. The first evaluation of the gate and confirmation can coincide if the running high is already old enough.

At j > i+5 the last five completed highs must all be strictly below the running maximum. Equal or higher highs reset the waiting window. The completed close at j−1 must be strictly below j−6. The first such decision before the original exit sells at open j, subject to adverse slippage. This counts five bars. Phase 4 requires contiguous minute data, so they also span five elapsed minutes here. The live runner disables D for an incomplete window. Confirmations require an aligned completed spot bar. A new trade starts fresh. A subsequent signal after exit may re-enter, never the same candle. P6–P9 have no V2 overlay.

Earlier executions take priority. An original exit at the boundary preempts D. A protective gap at an opening price wins an equal-price tie. A D open precedes a stop touched only later in that minute. Daily liquidation takes the open before later intrabar touches, while an already closing opening exit retains its reason. A shutdown prevents entries even when another exit wins. The original adverse SuperTrend direction uses ATR 10 and multiplier 3. RSI 55/45, bands, pivots, nearest eligible expiry, target premium and lot lookup are unchanged. No extra time filter. One position per index until closed.

P1–P6 reconcile on all 211 archived records and aggregate fees, monthly net, closed drawdown, MTM and matched capture. The common peak sum of ₹390,638.803 rounds to ₹390,638.80. Activation timestamps represent the first completed option minute crossing the gate. They are distinct from the next eligible decision boundary. Intrabar fill times identify the candle bucket. Peak timestamps use candle starts. No hindsight data enters execution.
"""
    (OUT/'rule_d_implementation_audit.md').write_text(notes,encoding='utf8')
    instructions=docs(count)
    text=f"""# Kingmaker Phase 5 | Final combination research

**Independent validation pending.** P7 led historical net. Its stop hurt matched entries and its lead came entirely from two additional trades. P6 was less sensitive to execution delays. Keep the frozen P6 versus P1 and P7 versus P6 comparisons. No live recommendation.

## Historical development results

{tab(f,'strategy name trades net nov dec pf closed_dd mtm_dd largest_loss capture ratio')}

{tab(f,'strategy volume_flags slip05 slip1 delay1 liq10 combined dd95')}

All nine portfolios used the same 172 qualifying signals across 26 archived dates and allowed later eligible re-entry. This is two lots **per position**, with simultaneous NIFTY and SENSEX permitted. Primary simulated capital ₹300,000. Baseline estimates include flagged volume. The historical ranks do not establish executable performance.

## 1–6. Rule D

1. November net ₹{d6.nov:,.2f}.
2. December net ₹{d6.dec:,.2f}.
3. ₹31,343.16 came from changes on matched trades. Three additional trades contributed −₹2,770.79 for a net ₹28,572.37. No originals were missed. Thirteen activations, ten D exits, all ten profitable, six improvements, four deteriorations and 24 unchanged trades. Blank original means additional.

{tab(changes,'key side original_net d_net delta reason')}

4. December 22 provided {c6.top1_share:.2f}% of the advantage. Without it ₹{c6.ex_top1_delta:,.2f} remained. Omitting the two largest improvement days left ₹{c6.ex_top2_delta:,.2f}. Three dates outperformed, four underperformed. Results are concentrated. The unadjusted paired bootstrap 95% interval is ₹{d6.ci_lower:,.2f} to ₹{d6.ci_upper:,.2f}.
5. Net remained positive after one minute (₹142,788.35) and two (₹150,339.68). Favorable delay outcomes can reflect changed entries.
6. The 40% point was not an isolated maximum. Every one-factor variant was profitable, but the advantage over original was sensitive to lower thresholds and best-date removal. Timing changes use the same aligned five-minute checks and change both the lookback and close comparison. No replacement specification was selected.

{tab(stab,'pct minutes net nov dec mtm_dd pf capture activated affected ex_best delta_ex_best')}

## 7–9. Interaction analysis

7. P7 added ₹3,965.21 to P6 and reduced the worst loss to ₹6,186.90. Matched exits cost ₹8,287.31, while re-entry added ₹12,252.52. Two stopped trades recovered above entry, including November 30 NIFTY which later reached the 40% threshold. Maximum overshoot was ₹186.90. A one-minute delay cut P7 net to ₹115,279.17. The stop did not establish a robust profit gain.
8. Daily protection reduced Rule D net by ₹14,015.46, with lower MTM drawdown. It removed losing re-entries but surrendered more on common trades.
9. P9 earned ₹141,716.15. It underperformed P6, P7, P8 and P5. Additional complexity did not improve historical profit. In this table subtract missed net from changed exits plus extra net.

{tab(agg,'left right changed_exit extra_net missed_net delta')}

## 10–15. Risk and execution

10. P5 and P9 tied for lowest MTM drawdown at ₹22,444.98.
11. P5 and P9 shared the smallest worst loss at ₹6,186.04.
12. P6 captured 42.83% on matched originals. Additional trades are excluded from that ratio. This compares against hindsight highs, not an attainable target.
13. P5 had the highest historical net/MTM ratio at {f.loc['P5','ratio']:.4f}.
14. All nine remained profitable at 10% and 20% participation. P4 led the 10% simulation. At 5%, P1–P3 each left 20 units open on December 16. Their blank results are incomplete. No incomplete result is ranked as a liquidity winner. The 10% combined stress includes one more minute and 0.50% each side. {((f.net-f.delay1)/f.net).idxmax()} was most sensitive to a one-minute delay by percentage of baseline net.
15. {f.best_day_share.idxmin()} had the smallest best-day share ({100*f.best_day_share.min():.2f}%). Relative to P1, P2 had the smallest best-improvement-date share. Removal diagnostics subtract contributions without generating replacement entries.

{tab(stress,'strategy cap5 cap10 cap20 combined')}

The strict model submits liquidation at 15:20 and tracks outstanding whole lots through 15:29, with the final completed close at 15:30. This differs from Phase 4's truncated 15:20 capacity check. Orders rest for a complete minute and use its closing price, capped at 5%, 10% or 20% of completed volume. Partial entries expire after five minutes. Each slice pays Phase 2 brokerage, STT, GST, exchange, regulatory and stamp costs separately. Gap stops use the opening gap in baseline, while the volume model waits for a rested execution. Remaining quantities have a last-close mark, a 10% haircut and a zero valuation sensitivity. None is an assumed exit. Unresolved days are marked and subsequent dates treated separately. Historical queue priority, spread and depth are unknown. Zero-volume and unchanged-price flags are diagnostics. Delays shift both sides, capped at mandatory exit for baseline stresses.

## 16–18. Cash constraints

16–17. One lot with halved INR thresholds, one lot with fixed INR thresholds and two lots respectively. Each minimum was checked by replay. Immediate reuse of sale proceeds is assumed. No credit or fractional lots.

{tab(balances,'strategy one_scaled one_fixed two')}

18. Two-lot affordability and net results follow. A rejected signal can leave room for a later, cheaper signal. The complete eight budgets and both one-lot models are in one_lot_vs_two_lots.csv.

{tab(scenarios,'strategy cash trades rejected net mtm_dd all_entries')}

## Risk benchmarks and uncertainty

{v.table(checks,list(checks.columns))}

True indicates a passed objective. Profit >₹150,000, MTM <₹25,000, largest loss magnitude <₹7,500, PF >3, capture >40%, net/MTM >6, positive months, positive excluding best day, positive at 1% slippage and no unresolved volume scenarios. No row passed all objectives. Monthly consistency ranks the lower monthly net. Execution resilience ranks the worst retention at 1%, one-minute delay and combined stress.

Each account used 10,000 day-block resamples, seed {p.SEED}, preserving synchronized minute-open MTM paths, including no-trade sessions. Realized close ties follow entry order. Drawdown recovery uses archived minute slots. December 9 is incomplete. Quote age cannot be recovered from OHLC. Overlapping exposures, only 17 original active dates, prior selection and resampling dependence make the percentiles descriptive only. No future probabilities are inferred.

## 19–23. Forward validation

19. Keep P6 versus P1 and P7 versus P6 primary. All other pairs are exploratory.
20. {count} offline tests passed, zero failed. The mocked transport is not an authenticated verification.
21–22. Commands and storage folder follow.
23. Fresh latency, data completeness, current instrument coverage, depth replenishment, real reconnects and live session reconciliation remain unverified. No independent trades were fabricated.

{instructions}
"""
    (OUT/'KINGMAKER_PHASE5_FINAL_REPORT.md').write_text(text,encoding='utf8')


def run(data=None):
    global OUT
    OUT=p.DATA/localnow().strftime('kingmaker_phase5_combination_%Y%m%d_%H%M%S')
    OUT.mkdir()
    print(OUT,flush=True)
    (OUT/'frozen_validation_manifest.json').write_text(json.dumps(manifest(),indent=2))
    count=test_runner(OUT)
    results=research(data if data is not None else k.prepare())
    visuals(results[0],results[2],results[3],results[4])
    final_report(results,count)
    inventory=[]
    for directory in [v.prev,p.V2,k.P3,PREV,p.DATA/'phase2_strategy_optimization',p.DATA/'phase2_strategy_optimization_dec21_23']:
        for source in directory.iterdir():
            if source.suffix in ('.md','.csv','.json'):
                inventory.append(dict(file=str(source.relative_to(ROOT)),sha256=p.digest(source)))
    save('prior_sources',inventory)
    later=[str(f) for f in p.DATA.rglob('*minute_????????.csv') if f.stem[-8:].isdigit() and f.stem[-8:]>'20261226']
    save('forward_validation_status',[dict(strategy=n,status='pending',authenticated=False,trades=0,
         checkpoints='25 50 75 100',later_files=json.dumps(later)) for n in P])
    print('Completed',OUT)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group()
    for flag in ['live','status','export']: action.add_argument('--'+flag,type=Path)
    action.add_argument('--test',action='store_true')
    args=parser.parse_args()
    if args.live: live(args.live.resolve())
    elif args.test:
        folder=p.DATA/localnow().strftime('kingmaker_phase5_tests_%Y%m%d_%H%M%S')
        folder.mkdir()
        print(folder)
        test_runner(folder)
    elif args.status or args.export: monitor((args.status or args.export).resolve(),bool(args.export))
    else: run()
