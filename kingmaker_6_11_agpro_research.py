"""Offline AGProLabs v1.5 adaptation for KINGMAKER. No trading interfaces."""
import sys,json,hashlib,pickle,csv
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import kingmaker_phase6_10_probability_research as y
from kingmaker_phase6_10_probability_research import x,k,v,h,g,M
root=Path('data')
old=root/'kingmaker_phase6_10_20261228_013727_560464'
last=root/'four_replay_20261228'
day='2026-12-28'
source=Path(r'C:\Users\rexso\.codex\attachments\f19787b0-c7cd-4dbd-81ba-e0455f865c30\Pasted text.txt')
parents={'C11':('C11','P0'),'C11 S3':('C11','S3'),'T10 V2':('T10','P0'),'P6-R':('P6-R','P0')}
variants=['A0','A1','A2','A3','A4']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
 out=root/('agpro_611_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
 out.mkdir()
 request=source.read_text(encoding='utf-8-sig')
 spec=dict(request=request.split('BEGIN REFERENCE SOURCE')[0],pine_hash=sha(source),source_lines=len(request.splitlines()),
 parents=parents,variants=variants,scenarios=[[s,l] for s in [.0025,.005] for l in [0,1]],
 details="""Continuous chronological archived five-minute index bars, Wilder SMA seed, latest confirmed pivot 10 each side, rightmost ties. U previous minute close, prior 80 completed five-minute bars before signal reference bar, 0.2 ATR inset. Proof on frozen plans for 60 subsequent complete five-minute bars, timeout only if full window available. Report ties separately. Trigger at minute end plus scenario lag, A0 wins fill ties. Levels monitored through 15:20 independently of actual exit. MTM at minute opens per Phase 6.8. Matched after-cost peak on baseline held option highs floored at zero including exit, capture aggregate net divided by summed peak. Compare combined and historical separately. Combined stress 50bp and one minute. Require positive historical and combined delta, smaller combined DD, worst no lower, positive combined stress delta. No ranking on failed alignment.""")
 p=out/'registry.json'
 p.write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf8')
 (out/'registry.sha256').write_text(sha(p))
 print(out)
 return out
if __name__=='__main__' and '--freeze' in sys.argv:
 freeze()
 sys.exit()
def anchors(df,t,d,U):
 b=df[df.timestamp<=str(t)]
 H,L,C=[b[n].to_numpy(float) for n in ['high','low','close']]
 if len(C)<14 or not np.isfinite([H,L,C]).all():raise ValueError('missing ATR data')
 prev=np.r_[C[0],C[:-1]]
 tr=np.maximum(H,prev)-np.minimum(L,prev)
 atr=tr[:14].mean()
 for val in tr[14:]:atr=(13*atr+val)/14
 R=1.5*atr
 z=-L if d==1 else H
 p=next((i for i in range(len(z)-11,9,-1) if z[i]>=max(z[i-10:i]) and z[i]>max(z[i+1:i+11])),None)
 swing=-d*z[p] if p is not None else np.nan
 status='absent' if p is None else 'invalid' if d*(U-swing)<=0 else 'valid'
 obs=(max(H[-81:-1]) if d==1 else min(L[-81:-1])) if len(C)>=81 else np.nan
 return dict(U=U,atr=atr,R=R,invalid=U-d*R,TP1=U+d*R,TP2=U+2*d*R,swing=swing,status=status,
 pivot_bar=b.timestamp.iloc[p] if p is not None else '',confirmed=b.timestamp.iloc[p+10] if p is not None else '',
 atr_bar=b.timestamp.iloc[-1],obstacle=obs,blocked=(.2*atr<d*(obs-U)<R-.2*atr) if np.isfinite(obs) else None,
 fib1=U+d*.272*abs(U-swing))
def proof(df,t,d,L):
 b=df[df.timestamp>=str(t+5*M)].iloc[:60]
 for a in b.itertuples():
  if not np.isfinite([a.high,a.low]).all():return 'unavailable'
  win=(a.high>=L['TP1'] if d==1 else a.low<=L['TP1'])
  loss=(a.low<=L['invalid'] if d==1 else a.high>=L['invalid'])
  if loss or win:return 'ambiguous' if win and loss else 'stop' if loss else 'win'
 return 'timeout' if len(b)==60 else 'unavailable'
def trigger(closes,L,d,u):
 if u=='A0' or (u=='A2' and L['status']!='valid'):return None,''
 floor=d*((L['swing'] if u=='A2' else L['invalid'])-L['U'])
 why='swing' if u=='A2' else 'ATR'
 for i,c in enumerate(closes):
  if not np.isfinite(c):raise ValueError('missing underlying')
  gain=d*(c-L['U'])
  if gain<=floor:return i,why
  if u=='A4' and gain>=2*L['R']:floor,why=L['R'],'TP1 floor'
  elif u in ('A3','A4') and gain>=L['R'] and floor<0:floor,why=0,'U floor'
 return None,''
def fill(a,z,j,why):
 if j>=z['j']:return z.copy()
 if not np.isfinite(a.open[j]) or a.open[j]<=0:raise ValueError('missing option')
 w=z.copy()
 h.close(w,a,j,why,False)
 w.update(gross=(w['sell']-w['buy'])*a.q,fees=w['entryfee']+w['exitfee'],slippage=(w['buy']-a.open[z['i']]+w['raw']-w['sell'])*a.q)
 return w
def save(name,rows):
 pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def setup():
 y.load()
 y.out=old
 y.init()
 raw,extra=y.raw_data()
 file=root/'candles/market_day_1minute_20261228.csv'
 quotes=[]
 with file.open() as f:
  for r in csv.DictReader(f):
   if r['option_type']=='INDEX':raw[r['index'],day].append(r)
   if r['symbol']=='NIFTY26DEC25450PE':quotes.append(r)
 with (last/'replay.tmp').open('rb') as f:_,pool,spots=pickle.load(f)
 x.days['C'].append(day)
 x.sig.update(pool)
 x.spot.update(spots)
 for a in pool['C',day]:x.lookup['C',a.key]=a
 frames={idx:pd.DataFrame(y.bars(raw,extra,'C',idx,5)) for idx in ['NIFTY','SENSEX']}
 a=next(a for a in pool['C',day] if not a.early)
 r=raw['NIFTY',day]
 P,R,S=v.k.traditional_pivots(raw['NIFTY','2026-12-24'])
 assert a.sym=='NIFTY26DEC25450PE' and a.q==130 and a.expiry[:10]=='2026-12-29'
 assert abs(S-a.pivot)<1e-6 and round(S,2)==25179.02 and float(r[14]['close'])==a.spot==25178.65
 assert len(set(q['instrument_token'] for q in quotes))==1
 master=pd.read_csv(root/'kite_instruments.csv',low_memory=False)
 inst=master[master.tradingsymbol==a.sym].iloc[0]
 assert str(inst.instrument_token)==quotes[0]['instrument_token'] and int(inst.lot_size)==65
 q={z['timestamp']:z for z in quotes}
 for i,t in enumerate(a.times):
  row=q[str(t)]
  assert row['expiry'][:10]==a.expiry[:10] and all(float(row[n])==getattr(a,n)[i] for n in ['open','high','low','close'])
 assert r[14]['timestamp'].endswith('09:29:00') and r[15]['timestamp']==str(a.t)
 save('alignment',[dict(token=inst.instrument_token,symbol=a.sym,S1=S,signal=a.spot,signal_bar=r[14]['timestamp'],fill_minute=r[15]['timestamp'],spot_open=r[15]['open'],option_open=a.open[0],peak=a.high[:49].max(),ST=a.flip)])
 print('alignment',S,a.flip,flush=True)
 return frames,raw
def baseline(label,s,l):
 name,rule=parents[label]
 trades,log=y.replay('C',name,rule,r=s,l=l,d=l)
 if s==.0025 and l==0:
  assert round(sum(z['net'] for d,z in trades.items() if d!=day))==[109791,122250,98116,74946][list(parents).index(label)]
  ref=pd.read_csv(old/'timing_attribution.csv').query("sample=='C' and parent==@name and rule==@rule").set_index('day')
  daily=pd.read_csv(root/'four_strategy_comparison_20261228/daily.csv').set_index('day')
  for d in x.days['C']:
   z=trades.get(d,{})
   if d==day:
    assert z['buy']==239.9 and z['sell']==157.1 and z['net']==-10864.47 and str(z['breach'])[11:16]=='10:18' and str(z['exit'])[11:16]=='10:19'
    assert x.lookup['C',z['key']].high[:49].max()==261.3 and str(z['entry'])[11:16]=='09:30'
   else:
    assert daily.at[d,label]==z.get('net',0)
    if z:
     for field in ['key','entry','exit','buy','sell','symbol','net','reason']:
      assert str(ref.at[d,'new_'+field])==str(z[field]),(label,d,field,ref.at[d,'new_'+field],z[field])
   recon.append(dict(parent=label,date=d,matched=True,**z))
 return trades
def first(mask):
 ids=np.flatnonzero(mask)
 return int(ids[0]) if len(ids) else None
def analysis(a,z,s,l,label,frames,raw):
 d=a.sign
 t=z['entry']
 start=z['start']
 i=z['i']
 O,H,B,C,_=x.spot['C',a.day,a.idx]
 rows=raw[a.idx,a.day]
 assert all(rows[j]['timestamp']==str(a.t+(j-a.start)*M) and float(rows[j]['close'])==C[j] for j in range(start-1,365))
 df=frames[a.idx]
 L=anchors(df,t,d,C[start-1])
 L.update(anchor_time=t,source_bar=rows[start-1]['timestamp'],source='completed 1m close',fill_bar_open=O[start],
          proof=proof(df,t,d,L))
 meta=dict(parent=label,bp=int(s*10000),lag=l,day=a.day)
 c=C[start:365]
 for key,sign in [('invalid',-d),('swing',-d),('TP1',d),('TP2',d)]:
  if key=='swing' and L['status']!='valid':continue
  level=L[key]
  touch=first(sign*((H if sign>0 else B)[start:365]-level)>=0)
  confirm=first(sign*(c-level)>=0)
  L[key+'_touch']=t+touch*M if touch is not None else None
  L[key+'_close']=t+(confirm+1)*M if confirm is not None else None
  if a.day==day and label=='C11' and s==.0025 and not l:
   row=dict(level=key,price=level,touch=L[key+'_touch'] or 'NOT REACHED',confirmed=L[key+'_close'] or 'NOT REACHED')
   if confirm is not None:
    j=i+confirm+1
    w=z.copy()
    h.close(w,a,j,'diagnostic',False)
    row.update(next=w['exit'],option=w['sell'],net=w['net'],saved=z['j']-j,delta=w['net']-z['net'],after_parent=j>z['j'])
   timeline.append(row)
 if a.day==day and label=='C11' and s==.0025 and not l:
  for name,j in [('A0 daily',z['j']),('SuperTrend alone',a.b)]:
   w=z.copy()
   h.close(w,a,j,'diagnostic',False)
   timeline.append(dict(level=name,price=z['limit'] if name=='A0 daily' else None,touch=z['breach'] if name=='A0 daily' else None,confirmed=w['exit'],next=w['exit'],option=w['sell'],net=w['net'],saved=z['j']-j,delta=w['net']-z['net'],after_parent=j>z['j']))
  save('dec28_minutes',[dict(time=t+j*M,spot_open=O[start+j],spot_close=C[start+j],option_open=a.open[i+j],option_high=a.high[i+j],option_low=a.low[i+j],option_close=a.close[i+j]) for j in range(len(c))])
 peak=max(0,z['net'],k.mark(a,z,max(a.high[i:z['j']])))
 for u in variants:
  offset,why=trigger(c,L,d,u)
  j=i+offset+1+l if offset is not None else None
  w=fill(a,z,j,why) if j is not None else z.copy()
  changed=w['j']<z['j']
  arm=L['TP1_close']
  held_peak=max(0,w['net'],k.mark(a,w,max(a.high[i:w['j']])))
  rec=dict(**meta,variant=u,**L,symbol=a.sym,side=a.side,qty=a.q,entry=t,buy=z['buy'],exit=w['exit'],sell=w['sell'],reason=w['reason'],
   fees=w['fees'],slippage=w['slippage'],gross=w['gross'],net=w['net'],base=z['net'],delta=round(w['net']-z['net'],2),base_exit=z['exit'],base_reason=z['reason'],base_peak=peak,giveback=peak-w['net'],held_giveback=held_peak-w['net'],
   trigger_bar=t+offset*M if j is not None else None,trigger_reason=why,candidate=t+(offset+1+l)*M if j is not None else None,
   pending=j is not None and j>z['j'] and j-l<=z['j'],tie=j==z['j'],parent_ambiguous=z['ambiguous'],changed=changed,armed=bool(u in ('A3','A4') and arm and arm<w['exit']),
   raw_open=w['raw'],overshoot=max(0,-w['net']-z['limit']),gap_cost=(a.close[w['j']-1]-w['raw'])*a.q,
   close_to_fill=(a.close[w['j']-1]-w['sell'])*a.q,limit=z['limit'],ST=a.flip,base_breach=z['breach'])
  path=a.open[i:w['j']]*a.q-z['debit']
  records.append(rec)
  paths[label,meta['bp'],l,u,a.day]=np.r_[path,w['net']]
def aggregate():
 trades=pd.DataFrame(records)
 save('trades',trades)
 save('reconciliation',recon)
 save('dec28_timeline',timeline)
 daily=[];matrix=[];proofs=[];veto=[];paired=[]
 days=x.days['C']
 for (label,bp,l,u),b in trades.groupby(['parent','bp','lag','variant']):
  tags=dict(parent=label,bp=bp,lag=l,variant=u)
  b=b.set_index('day').sort_index()
  for date in days:
   active=date in b.index
   daily.append(dict(**tags,day=date,active=active,net=b.at[date,'net'] if active else 0,delta=b.at[date,'delta'] if active else 0))
  best=b.delta.idxmax()
  for scope,ds in [('Nov',[d for d in days if d[5:7]=='11']),('Dec',[d for d in days if d[5:7]=='12']),('historical',days[:-1]),('Dec28',[day]),('combined',days),('ex_best',[d for d in days if d!=best])]:
   f=b.loc[b.index.isin(ds)]
   p=f.net
   q=f.delta
   eq=[0.]
   for d in f.index:eq.extend(eq[-1]+paths[label,bp,l,u,d])
   large=f.base>=10000
   matrix.append(dict(**tags,scope=scope,sessions=len(ds),active=len(f),net=p.sum(),wins=(p>0).sum(),losses=(p<0).sum(),worst=p.min(),dd=k.draw(np.array(eq)),emergency=(f.reason=='daily').sum(),
    delta=q.sum(),positive=q.clip(lower=0).sum(),negative=q.clip(upper=0).sum(),better=(q>0).sum(),worse=(q<0).sum(),unchanged=(~f.changed).sum(),flips=((f.base>0)&(p<0)).sum(),lost_large=-q[large].sum(),sacrificed_large=-q[large].clip(upper=0).sum(),
    days5=(p>=5000).sum(),days10=(p>=10000).sum(),peak=f.base_peak.sum(),capture=100*p.sum()/f.base_peak.sum() if f.base_peak.sum() else None,giveback=f.giveback.sum(),held_giveback=f.held_giveback.sum(),excluded=best if scope=='ex_best' else '',available=(f.status=='valid').sum(),armed=f.armed.sum(),ties=f.tie.sum(),pending=f.pending.sum()))
   if u=='A0':
    proofs.append(dict(**tags,scope=scope,**{n:(f.proof==n).sum() for n in ('win','stop','ambiguous','timeout','unavailable')}))
    blocked=f[f.blocked==True]
    veto.append(dict(**tags,scope=scope,flagged=len(blocked),unknown=f.blocked.isna().sum(),flagged_net=blocked.net.sum(),missed=(blocked.net>0).sum(),missed_profit=blocked.net.clip(lower=0).sum(),veto_net=p.sum()-blocked.net.sum()))
   if u in ('A3','A4'):
    parent='A1' if u=='A3' else 'A3'
    other=trades.query('parent==@label and bp==@bp and lag==@l and variant==@parent').set_index('day').loc[f.index]
    diff=p-other.net
    paired.append(dict(**tags,scope=scope,control=parent,delta=diff.sum(),changed=(f.exit!=other.exit).sum(),large_delta=diff[large].sum()))
 for n,r in [('stress_matrix',matrix),('sessions',daily),('proof',proofs),('obstruction',veto),('incremental',paired)]:save(n,r)
 return pd.DataFrame(matrix)
def run():
 global out,recon,records,paths,timeline
 out=Path(sys.argv[1])
 assert sha(out/'registry.json')==(out/'registry.sha256').read_text()
 spec=json.loads((out/'registry.json').read_text(encoding='utf8'))
 assert spec['pine_hash']==sha(source)
 files=[*Path('.').glob('kingmaker_phase*.py'),*root.glob('candles/*minute*.csv'),old/'timing_attribution.csv',old/'historical_probability_predictions.csv',last/'replay.tmp',y.prior/'replay.tmp',root/'kite_instruments.csv',*root.glob('four_strategy_comparison_20261228/*.csv'),*last.glob('*.csv'),*old.glob('*.csv'),*y.prior.glob('*.csv'),*old.glob('*.json')]
 before={p:sha(p) for p in files if p.suffix!='.env' and p.name!='.env'}
 recon=[];records=[];paths={};timeline=[]
 frames,raw=setup()
 for s,l in spec['scenarios']:
  for label in parents:
   for date,z in baseline(label,s,l).items():analysis(x.lookup['C',z['key']],z,s,l,label,frames,raw)
 table=aggregate()
 assert all(sha(p)==digest for p,digest in before.items())
 save('preservation',[dict(path=p,sha256=digest,unchanged=True) for p,digest in before.items()])
 print(table.query("scope=='combined' and bp==25 and lag==0")[['parent','variant','net','delta','dd','worst']])



def report():
 m=pd.read_csv(out/'stress_matrix.csv')
 norm=m.query('bp==25 and lag==0')
 base=norm.query("scope=='combined'").copy()
 def metric(frame,col):
  return [frame.query('parent==@p and variant==@u')[col].iloc[0] for p,u in zip(base.parent,base.variant)]
 base['historical_delta']=metric(norm.query("scope=='historical'"),'delta')
 base['stress_delta']=metric(m.query("scope=='combined' and bp==50 and lag==1"),'delta')
 a=base.query("variant=='A0'").set_index('parent')
 base['lower_dd']=base.dd<base.parent.map(a.dd)
 base['worst_ok']=base.worst>=base.parent.map(a.worst)
 base['shortlist']=base.lower_dd & base.worst_ok & (base.historical_delta>0)&(base.delta>0)&(base.stress_delta>0)
 save('decisions',base)
 def table(df,cols):
  labels=cols.split()
  def fmt(x):return f'{x:,.2f}' if isinstance(x,float) else str(x)
  return '\n'.join([' | '.join(labels),' | '.join(['---']*len(labels))]+[' | '.join(map(fmt,row)) for row in df[labels].values.tolist()])
 content="""# KINGMAKER 6.11 · AGProLabs v1.5 offline study

**Keep all four parents unchanged.** No variant clears all frozen checks. The fixed ATR stop improved every normal replay without sacrificing any profitable day. A single delayed SENSEX call on November 30 explains the reversal under stress. With 0.50% each side and an extra minute on both legs, C11, C11 S3 and T10 V2 turned ₹15,846.14 into −₹5,639.29 on that trade. That ₹21,485.43 sacrifice exceeded ₹19,975.06 saved elsewhere. For P6-R the sacrifice was ₹20,557.17 against the same savings.

## December 28, 2026 · IST

Kite token 16393218 matched NIFTY 25450 PE, December 29 expiry, 130 units. The 09:29 minute closed at 25,178.65 against S1 25,179.0167. At 09:30 the spot bar opened at 25,179.20. Exact synchronized ticks are unavailable. The last completed close is U. Option open ₹239.30 became ₹239.90 after adverse execution. The baseline option high was ₹261.30 at 10:06. The daily breach was in the 10:18 bar.

Level | Index | Touch bar | Confirmed | Next open time | Modeled sell | Net ₹ | Minutes saved | Δ ₹
---|---|---|---|---|---|---|---|---
A1 ATR | 25,217.75 | 09:35 | 09:36 | 09:36 | 209.90 | −4,013.66 | 43 | +6,850.81
A0 daily | — | 10:18 | 10:19 | 10:19 | 157.10 | −10,864.47 | 0 | 0
SuperTrend alone | — | — | 10:20 | 10:20 | 147.40 | −12,123.05 | −1 | −1,258.58
Swing alone | 25,348.35 | 10:51 | 10:52 | 10:52 | 102.95 | −17,890.46 | −33 | −7,025.99
TP1 | 25,139.55 | NOT REACHED | — | — | — | — | — | —
TP2 | 25,100.45 | NOT REACHED | — | — | — | — | — | —

The 09:35 candle closed at 25,221.75. Its end and the next bar open share the 09:36 clock time. ATR fired before both existing exits. TP1 never armed. A3 and A4 followed A1. A2 kept the daily exit. Later rows are isolated diagnostics. No separate Phase 6.11 pivot reclaim or faster SuperTrend audit was available.

## Results in rupees

Each parent had its own ₹100,000, two lots, one trade across both indices and no re-entry. All 24 archived sessions reconciled against Phase 6.10, including contract, entry, exit, fills, reason and net for active days. December 28 adds one shared loss. The 18 entries per parent are correlated. Historical delta excludes December 28, which was also A1's best incremental day. Stress delta uses its own recomputed parent. DD is intraday drawdown.

"""+table(base,'parent variant net wins losses worst dd delta historical_delta stress_delta')+"""

## Decisions

- **C11** retains A0. A1 lost its advantage under delay. A3 cost ₹27,789.19 versus A1. A4 recovered ₹4,696.97 versus A3 on just one exit.
- **C11 S3** retains A0. A3 cost ₹32,559.62 versus A1. A4 changed no additional normal exit.
- **T10 V2** retains A0. A3 cost ₹13,062.54 versus A1. A4 matched A3.
- **P6-R** retains A0. A3 and A4 improved combined net but each lost ₹2,231.72 versus A0 before December 28. Each gave up ₹6,370.74 versus A1.

The latest confirmed swing was valid on all 18 normal trades per parent. A2 matched A0 throughout. Tightening after TP1 sacrificed ₹36,197.04, ₹37,792.64, ₹19,355.45 and ₹0 respectively on baseline ₹10k+ winners. No additional TP2 protection restored these large gains.

## Source and overlap audit

AGProLabs' chart planner can follow the current close with a pivot or range origin and a changing ATR, swing or percentage stop. A pivot appears only after ten bars to its right. Automatic direction, alerts and moving anchors are excluded. The chart adds signed leg length times max(fib ratio − 1, 0), or signed risk times the R multiple, or averages both. The 1.272 diagnostic uses the confirmed swing. Only fixed underlying levels determine adapted exits.

The chart weights distance, obstruction, trend, progress, volatility and confluence at 22%, 24%, 18%, 14%, 12% and 10% plus a sensitivity offset. This heuristic uses a 0.20 ATR tag tolerance and 0.30 ATR near threshold. The prior 80-bar extreme must lie strictly inside the path with 0.20 ATR clearance at each end. Adapted stops require actual closes. The hypothetical veto flagged two trades per parent, including one winner worth ₹2,686.55 (₹3,095.25 for P6-R). Flagged net was −₹4,090.33 (−₹3,681.63 for P6-R). It did not flag December 28. No veto applied.

The Pine proof tracks a pending changed chart plan, checks invalidation first, excludes unresolved 60-bar timeouts and displays after six resolutions. Its plan can differ from a filled trade. Our separate frozen-plan diagnostic checks 60 full subsequent five-minute bars independent of exit, separating ties. C11, T10 V2 and P6-R each had 14 target first and 4 stop first. S3 had 15 and 3. Ambiguous, timeout and unavailable counts were all zero at normal execution. These counts do not measure trading win rates.

Phase 2 protect ATR 1.5 already tested the core A1 idea with an exponentially initialized ATR. It also tested a swing stop. Phase 4 used a gain-gated swing, Phase 6.7 combined a swing with a half exit at 1R and breakeven, and Phase 6.9 tested an armed ATR trail. A3 and A4 retain both lots and move the underlying floor next bar. Repeated concepts and identical ledgers add no independent evidence.

## Reading the files

Wilder ATR uses an initial 14-bar mean then recursive smoothing over available archived five-minute bars, carrying across sessions and archive gaps. The latest confirmed swing uses rightmost ties. The final completed one-minute close anchors each scenario. Touch timestamps label minute starts. Confirmation timestamps label ends. Pending and equal-fill events retain existing priority. The prior daily limits of ₹7,000 on SENSEX expiry calendar days and ₹10,000 otherwise, locks, Rule D, SuperTrend and 15:20 ceiling remain active. No daily profit cap. Fills use the next option open after confirmation plus scenario delay, adverse rounding and parent costs.

See stress_matrix.csv for November, December including the 28th, prior history, December 28, combined and excluding each best incremental day. MTM uses opening marks less entry debit and realized net at exit. Capture divides aggregate net by summed nonnegative after-cost baseline peaks from held option highs and final exits. Giveback uses those same windows. Held giveback uses actual holding periods. Minute highs are theoretical opportunities. The trades and sessions files include unchanged positions and idle days. Trigger timestamps after exit describe diagnostic paths only. See proof.csv, obstruction.csv, incremental.csv, decisions.csv and preservation.csv for checks. No live changes.
"""
 (out/'report.md').write_text(content,encoding='utf8')
if __name__=='__main__':
 if '--report' in sys.argv:out=Path(sys.argv[1])
 else:run()
 report()
