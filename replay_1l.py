import kingmaker_phase6_7_atlb_research as b
from kingmaker_phase6_7_atlb_research import p,M,g,parents,screen,correlated,make_trade,pd
def run(parent,k,r=.0025,i=0,d=0):
    c=parents[parent];rows=[];skips=[];cash=100000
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
                elif mode=='Once' and a.idx in seen:why='repeat index'
                elif (parent=='T10' or mode=='Single') and (count or pending):why='daily cap or pending'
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
if __name__=='__main__':
    b.out=p.DATA/"comparison_1l"/"inputs"
    b.out.mkdir(parents=True,exist_ok=True)
    b.prepare(b.f.k.prepare())
    out=p.DATA/'comparison_1l'
    out.mkdir(exist_ok=True)
    ref=pd.read_csv(p.DATA/'kingmaker_phase6_7_20261227_011848_731604/trades.csv').query("variant=='V0' and rate==0.0025 and entry_delay==0 and exit_delay==0")
    days=pd.DataFrame(index=p.days)
    summary=[];ledger=[]
    for mode in ['Original','Once','Single']:
        for name in ['C11','T10','P6-R']:
            rows,sk=run(name,0)
            if mode=='Original':
                base={z.key:round(z.net,2) for z in ref[ref.parent==name].itertuples()}
                assert base=={z['key']:round(z['net'],2) for z in rows}
            if mode=='Once':assert not any(z['reentry'] for z in rows)
            if mode=='Single':assert len(set(z['day'] for z in rows))==len(rows)
            s=b.summarize(rows,sk,rows,p.days)
            y=b.daily(rows,p.days)
            assert abs(y.sum()-s['net'])<.01
            summary.append(dict(mode=mode,strategy=name,capital_skips=sum(z['reason']=='capital' for z in sk),**{k:s[k] for k in 'trades wins losses net mtm_dd worst_day fees required'.split()}))
            days[mode+' '+name]=y
            days[mode+' '+name+' count']=[sum(z['day']==t for z in rows) for t in p.days]
            for z in rows:ledger.append(dict(mode=mode,strategy=name,**{k:z[k] for k in 'day symbol side entry exit quantity buy gross fees net reason reentry'.split()}))
    for title,df in [('daily',days.rename_axis('Date').reset_index()),('summary',pd.DataFrame(summary)),('trades',pd.DataFrame(ledger))]:
        df.to_csv(out/(title+'.csv'),index=False,float_format='%.2f')
    print(pd.DataFrame(summary).to_string(index=False))
