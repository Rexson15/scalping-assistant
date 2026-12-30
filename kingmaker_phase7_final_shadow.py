"""Paper only. Ordered JSONL input from a separately authorized market-data adapter."""
import json,sys,copy
from datetime import datetime,timedelta,timezone
from pathlib import Path
from kingmaker_phase6_12_hybrid_research import g,h
minute=timedelta(minutes=1)
IST=timezone(timedelta(hours=5,minutes=30))
def dt(s):
 t=datetime.fromisoformat(s)
 if not t.tzinfo:raise ValueError('timezone required')
 return t.astimezone(IST)
def stale(age):return age<0 or age>2000
class Shadow:
 def __init__(self):
  self.accounts={n:dict(cash=100000,position=None,pending=None,used=None) for n in ['P3','V11','P3_delay','T10','P6-R']}
  self.last=None
 def event(self,e):
  t=dt(e['exchange']);recv=dt(e['receipt']);now=dt(e['processed'])
  if (self.last and now<self.last) or now<recv:raise ValueError('processing order')
  self.last=now;age=(now-t).total_seconds()*1000
  records=[]
  def log(status,**kw):records.append(dict(account=n,status=status,event=e,age_ms=age,cash=a['cash'],**kw))
  if e['type']=='signal':
   # Ranked, already validated candidates from a completed-bar feed.
   for n in ['P3','V11','P3_delay','T10','P6-R']:
    a=self.accounts[n]
    if a['used']==t.date() or a['pending'] or a['position']:continue
    if t.minute%5 or t.strftime('%H:%M')<'09:20' or t.strftime('%H:%M')>='14:45':continue
    picks=[q for q in e['ranked'] if not(q['index']=='SENSEX' and q['expiry']==t.date().isoformat())]
    if not picks:log('no eligible contract');continue
    if n in ('T10','P6-R'):picks.sort(key=lambda c:c['index']!='NIFTY')
    a['pending']=dict(signal=t,processed=now,choices=picks,chosen=None if n=='P3' else picks[0],ready=t+(minute if n in ('P3','P3_delay') else timedelta()),decision=now)
    log('signal')
   return records
  for n,a in list(self.accounts.items()):
   q=a['pending'];p=a['position']
   if (q and q['signal'].date()!=t.date()) or (p and p['entry'].date()!=t.date()):
    log('unresolved prior session');continue
   if q and t>=q['ready']+minute:
    log('pending expired');a['pending']=None;continue
   if q and not q['chosen'] and e['type']=='spot' and e['index']==q['choices'][0]['index']:
    if stale(age) or t<=q['processed']:continue
    c=q['choices'][0];gap=(e['price']-c['pivot'])*(1 if c['side']=='CE' else -1)
    if gap>0:
     q.update(chosen=c,decision=now);log('accepted',pivot=c['pivot'],distance=gap,contract=c['symbol'])
    else:
     cf='CF-'+q['signal'].isoformat()+'-'+c['symbol']
     self.accounts[cf]=copy.deepcopy(a)
     self.accounts[cf]['pending'].update(chosen=c,decision=now)
     log('rejected',distance=gap,contract=c['symbol'],counterfactual=cf)
     q['choices'].pop(0)
     if not q['choices']:a['pending']=None
    continue
   if e['type']=='bar' and p and p['symbol']==e['symbol'] and not p.get('reason'):
    if t<p['entry']+minute:continue
    if p.get('bar') and t!=p['bar']+minute:
     log('bar gap');continue
    p['bar']=t;p['highs'].append(e['high']);p['closes'].append(e['close'])
    s=p['sign'];reason=None
    pct,w=(40,5) if n=='P6-R' else (50,3)
    B=p['buy'];peak=max(p['highs'])
    if peak>=B*(1+pct/100) and not p.get('armed'):
     p['armed']=True;log('Rule D armed')
    if n in ('T10','P6-R'):
     if p.get('floor') and e['low']<=p['floor']:reason='lock'
     if not p.get('floor') and peak>=B*(1.20 if n=='T10' else 1.15):
      p['floor']=g.up(B*1.1,p['tick']);log('lock armed',floor=p['floor'],ambiguous=e['low']<=p['floor'])
    if t.minute%5==0:
     if e['st10']==-s:reason=reason or 'SuperTrend'
     if h.f.confirms(B,p['highs'],p['closes'],pct,w):reason=reason or 'D'
     if n not in ('T10','P6-R') and e['st7']==-s:
      log('ST9 trigger');reason=reason or 'ST9'
    if t<=p['until'] and s*(e['spot_close']-p['U'])<=-1.5*p['atr']:reason=reason or 'ATR'
    if reason:p.update(reason=reason,decision=now);log('exit decision',reason=reason)
    continue
   if e['type']!='quote':continue
   c=p or (q and q['chosen'])
   if not c or c['symbol']!=e['symbol']:continue
   if stale(age) or not 0<e['bid']<=e['ask']:log('invalid or stale quote');continue
   qty=2*c['lot'];idx=c['index'];tick=c['tick']
   if not p:
    if t<q['ready'] or t<=q['decision']:continue
    if t.strftime('%H:%M')>='14:45' or t>=q['ready']+minute:
     log('entry timeout');a['pending']=None;continue
    if e['ask_qty']<qty:log('insufficient ask');continue
    buy=h.price(e['ask'],.0025,True,tick);cost=buy*qty+g.fee(idx,buy,qty,True)
    if cost>a['cash']:log('unaffordable');a['pending']=None;continue
    duration=999 if n in ('T10','P6-R') else 20 if n=='V11' else 15
    a.update(used=t.date(),pending=None,cash=a['cash']-cost,position=dict(**c,entry=t,buy=buy,cost=cost,peak=0,highs=[],closes=[],U=e['last_completed_spot'],until=t+duration*minute,sign=1 if c['side']=='CE' else -1))
    log('paper buy',buy=buy,slippage=buy-e['ask'],latency_ms=(t-q['decision']).total_seconds()*1000,atr_minutes=duration,signal=str(q['signal']),anchor=e['last_completed_spot'])
   else:
    if t<=p['entry']:continue
    if t.strftime('%H:%M')>='15:20' and not p.get('reason'):p.update(reason='squareoff',decision=t-timedelta(microseconds=1))
    if e['bid_qty']<qty:log('insufficient bid');continue
    sell=h.price(e['bid'],.0025,False,tick);credit=sell*qty-g.fee(idx,sell,qty,False)
    pnl=round(credit-p['cost'],2);p['peak']=max(p['peak'],pnl)
    if not p.get('reason') and pnl<=-(7000 if p['sensex_expiry_day'] else 10000):
     p.update(reason='daily',decision=now);log('daily decision');continue
    if p.get('reason') and t>p['decision']:
     a.update(cash=a['cash']+credit,position=None)
     log('paper exit',sell=sell,slippage=e['bid']-sell,net=pnl,giveback=p['peak']-pnl,reason=p['reason'],latency_ms=(t-p['decision']).total_seconds()*1000)
  return records
if __name__=='__main__':
 engine=Shadow()
 with Path(sys.argv[1]).open('x',encoding='utf8') as f:
  for line in sys.stdin:
   e=json.loads(line)
   f.write(json.dumps(dict(input=e,records=engine.event(e)))+'\n');f.flush()
  f.write(json.dumps(engine.accounts,default=str)+'\n')


