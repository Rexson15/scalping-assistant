import unittest,json,sys
from unittest.mock import patch
from types import SimpleNamespace as NS
import kingmaker_phase6_14_final_hybrid_research as t
import kingmaker_phase7_final_shadow as paper
from pathlib import Path
d=Path(sys.argv.pop(1)) if len(sys.argv)>1 and sys.argv[1].startswith('data') else sorted(Path('data').glob('final_614_*'))[-1]
t.r.out=d
b=t.read('trades')
a=t.a
p=t.np
class Audit(unittest.TestCase):
 def test_baselines(self):
  ref=t.read('baseline_reconciliation')
  self.assertEqual(len(ref),75)
  self.assertTrue(ref.matched.all())
  for n,v in zip(t.controls,[123601.19,144339.64,101993.15,78732.59]):self.assertAlmostEqual(b[b.strategy==n].net.sum(),v)
 def test_revalidate(self):
  self.assertFalse(a.valid(-1,25179.20,25179.02));self.assertTrue(a.valid(-1,25178,25179.02))
 def test_selection(self):
  with patch.object(t.x,'fill_ok',return_value=''),patch.object(a,'edge',side_effect=[1,2]):
   self.assertEqual(a.priority([1,2],True,100000,.0025),[2,1])
 def test_delay(self):
  self.assertTrue((b[b.strategy.isin(['P3','P3_delay'])].i==1).all())
  self.assertEqual((t.read('complete_daily_pnl').P3!=t.read('complete_daily_pnl').P3_delay).sum(),2)
 def test_reversal(self):
  f=t.read('dec29_minute_reconstruction').fast75
  self.assertEqual((f[114],f[119]),(-1,1))
 def test_confirm(self):
  self.assertFalse(t.condition(2,True,False,15,True,True,True));self.assertTrue(t.condition(2,True,True,15,True,True,True))
 def test_conditional(self):
  for i in range(8,12):
   self.assertFalse(t.condition(i,True,False,31,False,False,False));self.assertTrue(t.condition(i,True,False,30,True,True,True))
 def test_original(self):
  self.assertTrue((b.reason=='SuperTrend').any());self.assertFalse((b[b.strategy=='P_noST'].reason=='SuperTrend').any())
 def test_activation(self):self.assertEqual(t.first_hit(p.array([2]),1,1.5),1)
 def test_deactivation(self):self.assertIsNone(t.first_hit(p.array([0,2]),1,1.5))
 def test_boundary(self):self.assertEqual(t.first_hit(p.array([1.5]),1,1.5),1)
 def test_lock(self):
  self.assertEqual(t.h.floor_at(NS(tick=.05),dict(buy=100),dict(arm=20,lock=10),0,120),110)
  self.assertTrue(b[b.reason=='lock'].lock.notna().all())
 def test_D(self):self.assertTrue(b[b.reason=='D'].ruleD.notna().all())
 def test_stagnation(self):
  self.assertTrue(t.h.f.confirms(100,[155,145,144,143],[151,144,143,142],50,3))
  self.assertFalse(t.h.f.confirms(100,[155,145,144,156],[151,144,143,142],50,3))
 def test_priority(self):self.assertEqual(t.m.decide(2,2,2),(2,'parent'))
 def test_pending(self):
  self.assertTrue((b.exit>=b.decision).all());self.assertTrue((b.exit.str[11:]<='15:20:00').all())
  e=paper.Shadow();q=dict(type='signal',exchange='2026-12-29T12:25:00+05:30',ranked=[dict(index='NIFTY',symbol='X')]);q['processed']=q['receipt']=q['exchange']
  self.assertEqual(len(e.event(q)),5);self.assertEqual(e.event(q),[])
  self.assertTrue(paper.stale(2001))
 def test_missing(self):self.assertRaises(ValueError,t.h.price,float('nan'),.0025,True,.05)
 def test_cash(self):
  for _,g in b.groupby('strategy'):self.assertTrue((g.debit<=100000+g.net.cumsum()-g.net).all())
 def test_overshoot(self):
  self.assertTrue(p.allclose(b.overshoot,[max(0,-z.net-t.k.limit(z.day)) for z in b.itertuples()]));self.assertGreater(b.overshoot.max(),0)
 def test_expiry(self):
  self.assertTrue((b.expiry>=b.day).all());self.assertFalse(((b['index']=='SENSEX')&(b.day==b.expiry)).any())
 def test_single(self):self.assertFalse(b.duplicated(['strategy','day']).any())
 def test_prefix(self):
  f=t.read('dec29_minute_reconstruction')
  for i in [100,120,125,140]:
   part=f.iloc[:i]
   line=t.r.st(part.high.values,part.low.values,part.close.values,7,2)[0]
   full=t.r.st(f.high.values,f.low.values,f.close.values,7,2)[0]
   self.assertTrue(p.allclose(line,full[:i],equal_nan=True))
 def test_hashes(self):
  for path,digest in json.loads((d/'research_configuration.json').read_text(encoding='utf8'))['hashes'].items():self.assertEqual(t.sha(Path(path)),digest,path)
if __name__=='__main__':unittest.main()
