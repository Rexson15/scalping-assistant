"""Replay P6 with completed spot candle filters, leaving frozen inputs unchanged."""
from collections import defaultdict
import pandas as pd
import kingmaker_phase5_combination_research as f

def filters(a):
    x=f.k.under[a.g,a.idx,5,a.sign]
    b=x.loc[a.t]
    direction=1 if a.side=='CE' else -1
    size=b.high-b.low
    wick=b.high-b.close if direction==1 else b.close-b.low
    strong=size>0 and direction*(b.close-b.open)>=.6*size and wick<=.2*size
    prev=a.t-5*f.M
    structure=False
    if prev in x.index and prev.date()==a.t.date():
        c=x.loc[prev]
        structure=direction*(b.high-c.high)>0 and direction*(b.low-c.low)>0
    return [True,strong,structure,strong and structure]

def main():
    f.k.setup(f.k.prepare())
    f.init_bars()
    p=f.p
    original=p.signals
    print(len(p.days),p.days[0],p.days[-1],len(p.pool),flush=True)
    flags={a.key:filters(a) for a in p.pool}
    summary=[]
    trades=[]
    for i,label in enumerate(['P6','Strong','Structure','Both']):
        p.signals=defaultdict(list,{k:[a for a in group if flags[a.key][i]] for k,group in original.items()})
        rows=f.run_one('P6')[0]
        if i==0:
            ref=pd.read_csv(p.DATA/'kingmaker_phase5_combination_20261226_020420'/'portfolio_trade_details.csv')
            ref=ref[ref.strategy=='P6']
            assert [(r['key'],round(r['net'],2)) for r in rows]==list(zip(ref.key,ref.net.round(2)))
        trades.extend(dict(test=label,**r) for r in rows)
        stats=p.metrics(rows)
        summary.append(dict(test=label,**{k:stats[k] for k in ['trades','wins','net','mtm_dd','largest_loss']},late=sum(r['net'] for r in rows if r['day']>='2026-12-21')))
    p.signals=original
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    pd.DataFrame(summary).to_csv(p.DATA/'p6_price_action.csv',index=False)
    pd.DataFrame(trades).to_csv(p.DATA/'p6_price_action_trades.csv',index=False)

if __name__=='__main__':
    main()
