"""Paper-only quote recorder. Feed timestamped observations from a read-only source.
No broker client or network dependency. One SQLite ledger per run, separate accounts.
"""
import sqlite3,json
from datetime import timedelta

def executable(depth,qty):
    value=0
    for price,size in depth:
        if price<=0 or size<0:return None
        take=min(size,qty)
        value+=price*take
        qty-=take
        if not qty:return value
    return None

def observe(side,quantity,signal,processed,exchange,received,bids,asks,ltp,intended,reason='',age_limit=2,spread_limit=.005):
    if any(t.utcoffset()!=timedelta(hours=5,minutes=30) for t in [signal,processed,exchange,received]):raise ValueError('IST required')
    if quantity<=0 or side not in ('buy','sell'):raise ValueError('paper side or quantity')
    bid=bids[0][0] if bids else 0
    ask=asks[0][0] if asks else 0
    age=(received-exchange).total_seconds()
    spread=(ask-bid)/((ask+bid)/2) if ask>0 and bid>0 else None
    buy=executable(asks,quantity);sell=executable(bids,quantity)
    entry=buy/quantity if buy else None
    exit_px=sell/quantity if sell else None
    fill=entry if side=='buy' else exit_px
    rejected='stale' if age>age_limit or age<0 else 'timing' if processed<signal or exchange<processed or received<processed else 'spread' if spread is None or spread<0 or spread>spread_limit else 'depth' if fill is None else ''
    if rejected:fill=None
    return dict(signal=str(signal),processed=str(processed),exchange=str(exchange),received=str(received),bid=bid,ask=ask,bids=bids,asks=asks,
        side=side,quantity=quantity,ltp=ltp,spread=spread,intended_entry=intended if side=='buy' else None,intended_exit=intended if side=='sell' else None,
        executable_entry=entry,executable_exit=exit_px,simulated_fill=fill,slippage=(fill-intended)*(1 if side=='buy' else -1) if fill else None,
        latency=(received-signal).total_seconds(),quote_age=age,exit_reason=reason,rejected=rejected)

class Paper:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS account(name TEXT PRIMARY KEY,cash REAL);
        CREATE TABLE IF NOT EXISTS position(name TEXT,symbol TEXT,qty INTEGER,PRIMARY KEY(name,symbol));
        CREATE TABLE IF NOT EXISTS log(name TEXT,id TEXT,symbol TEXT,event TEXT,PRIMARY KEY(name,id));
        """)
    def record(self,name,event_id,symbol,event,fees):
        z=dict(event,fees=fees)
        if fees<0:raise ValueError('negative fees')
        with self.db as db:
            db.execute('INSERT OR IGNORE INTO account VALUES(?,300000)',(name,))
            cash=db.execute('SELECT cash FROM account WHERE name=?',(name,)).fetchone()[0]
            pos=db.execute('SELECT qty FROM position WHERE name=? AND symbol=?',(name,symbol)).fetchone()
            if z['simulated_fill'] is not None:
                buy=z['side']=='buy'
                amt=z['quantity']*z['simulated_fill']
                if (buy and (pos or cash<amt+fees)) or (not buy and (not pos or pos[0]!=z['quantity'])):
                    z.update(rejected='position or funds',simulated_fill=None,slippage=None)
                else:
                    if buy:db.execute('INSERT INTO position VALUES(?,?,?)',(name,symbol,z['quantity']))
                    else:db.execute('DELETE FROM position WHERE name=? AND symbol=?',(name,symbol))
                    cash+=(-amt if buy else amt)-fees
                    db.execute('UPDATE account SET cash=? WHERE name=?',(cash,name))
            db.execute('INSERT INTO log VALUES(?,?,?,?)',(name,event_id,symbol,json.dumps(dict(z,cash=cash))))
        return z
