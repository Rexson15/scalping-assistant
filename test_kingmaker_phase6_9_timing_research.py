import unittest,sys
import numpy as np
from datetime import datetime
import kingmaker_phase6_9_timing_research as x

def data(n=18):
 return tuple(np.array([a]*n,float) for a in [10,11,9,10,1])
class Timing(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  if not hasattr(x,'lookup'):
   x.out=sorted(p for p in x.root.glob('kingmaker_phase6_9_*') if (p/'leaderboard.csv').exists())[-1]
   x.load()
  cls.t=x.read('trades')
  cls.l=x.read('leaderboard')
  cls.a=x.sig['C','2026-11-05'][0]
 def test_frozen(self):
  self.assertEqual(x.hashfile(x.out/'registry.json'),(x.out/'registry.sha256').read_text())
 def test_truncation(self):
  y=np.random.default_rng(12).normal(size=650)
  np.testing.assert_allclose(x.aligned(y[:520]),x.aligned(y)[:520],equal_nan=True)
  for (c,key),a in x.lookup.items():
   if a.early:continue
   raw=x.spot[c,a.day,a.idx]
   for u in [4,5,6,8,9,15]:
    t,reason=x.waiting(a,u,raw)
    self.assertEqual((t,reason),x.waiting(a,u,tuple(z[:a.start+t] for z in raw)))
 def test_opening(self):
  self.assertEqual(x.opening([12]*15+[15]),12)
  self.assertTrue(np.isnan(x.opening([12]*14)))
 def test_incomplete(self):
  bars=[{'timestamp':'2026-11-05 09:1%d:00'%i,'close':1,'open':1,'high':2,'low':0} for i in range(5,10)]
  self.assertEqual(len(x.v.k.aggregate_bars(bars,5)),1)
  self.assertFalse(x.v.k.aggregate_bars(bars[:-1],5))
  bars[0]['partial']=1
  self.assertFalse(x.v.k.aggregate_bars(bars,5))
 def test_alignment(self):
  z=x.aligned(np.arange(510))
  self.assertTrue(np.isnan(z[477]))
  self.assertEqual(z[478],280)
  self.assertEqual(x.aligned(-np.arange(500))[478],-280)
 def test_volume(self):
  for z in [[0]*105,[1]*104,[1]*104+[np.nan]]:self.assertTrue(np.isnan(x.volume(z)))
  self.assertEqual(x.volume([1]*100+[2]*5),2)
 def test_gap(self):
  z=data();z[2][7]=12
  self.assertEqual(x.zone(z,8),(11,12))
  self.assertIsNone(x.zone(z,7))
  self.assertIsNone(x.zone(z,11))
  self.assertEqual(x.check_zone(9,13,10,11,12),-1)
  self.assertEqual(x.check_zone(11,13,13,11,12),1)
 def test_last_opposite(self):
  z=data();z[3][4]=9.5;z[3][6]=9.5;z[2][6]=8
  self.assertEqual(x.zone(z,8,True),(8,11))
 def test_sweep(self):
  z=data();z[1][5]=12;z[3][5]=11;z[3][10]=9
  self.assertEqual(x.cisd(z,5,11),11)
  self.assertIsNone(x.cisd(z,5,6))
  z[3][10]=10;z[3][11]=9
  self.assertIsNone(x.cisd(z,5,12))
 def test_sweep_no_reset(self):
  z=data();z[1][5]=12;z[3][5]=11;z[1][6]=13;z[0][6]=8;z[3][7]=9
  self.assertEqual(x.cisd(z,5,12),8)
 def test_mirror(self):
  z=data();z[2][6]=7;z[3][6]=8;z[3][8]=11
  self.assertEqual(x.cisd(x.orient(z,-1),5,12),9)
  self.assertEqual(x.earlier([5,4,3],-1,4.5,4.5),2)
  self.assertEqual(x.earlier([-5,-4,-3],1,-4.5,-4.5),2)
 def test_trail(self):
  z=data();z[3][6]=14;z[2][6]=5
  self.assertIsNone(x.trail(z,5,6,7))
  self.assertEqual(x.trail(z,5,6,8),8)
 def test_early(self):
  self.assertIsNone(x.earlier([1,2,3,4,10],1,5,6))
  self.assertEqual(x.earlier([1,8,9,9],1,5,6),2)
 def test_pending(self):
  a=x.NS(start=5,sign=1,tr=1,impulse=True)
  self.assertEqual(x.waiting(a,4,data()),(5,'timeout'))
  self.assertEqual(x.waiting(a,4,data(),8),(3,'opposite'))
  a.start=329
  self.assertEqual(x.waiting(a,4,data(350)),(1,'cutoff'))
 def test_priority(self):
  z=x.replay('C','T10',0)[0]['2026-11-05']
  self.assertEqual(z['index'],'NIFTY')
  self.assertEqual([a.idx for a in x.sig['C','2026-11-05'][:2]],['NIFTY','SENSEX'])
 def test_exposure(self):
  self.assertFalse(self.t.duplicated(['cohort','parent','variant','day']).any())
  self.assertTrue((self.t.quantity==self.t['index'].map({'SENSEX':40,'NIFTY':130})).all())
  self.assertTrue((self.t.prior_volume>=self.t.quantity).all())
 def test_limit(self):
  self.assertEqual(x.k.limit('2026-11-19'),7000)
  self.assertEqual(x.k.limit('2026-11-20'),10000)
  self.assertFalse(((self.t['index']=='SENSEX')&(self.t.dte==0)).any())
 def test_overshoot(self):
  z=x.replay('C','T10',0)[0]['2026-11-19']
  self.assertEqual(z['net'],-7731.19)
  self.assertAlmostEqual(z['overshoot'],731.19)
  self.assertEqual(z['index'],'NIFTY')
 def test_partial(self):
  self.assertEqual([len(x.days[c]) for c in 'AC'],[23,24])
  for c in 'AC':
   self.assertNotIn('2026-12-09',x.days[c])
   self.assertNotIn('2026-12-21',x.days[c])
  self.assertNotIn('2026-12-14',x.days['C'])
 def test_squareoff(self):
  self.assertTrue((self.t.exit.str[11:16]<='15:20').all())
  self.assertTrue((self.t.entry.str[11:16]<'14:45').all())
  self.assertTrue((self.t.exit>self.t.entry).all())
 def test_capital(self):
  self.assertEqual(x.fill_ok(self.a,0,1,.0025),'cash')
  self.assertLessEqual(x.read('stress').required.max(),100000)
 def test_accounting(self):
  self.assertLess((self.t.gross-self.t.fees-self.t.net).abs().max(),.006)
  self.assertTrue(x.read('reconciliation').passed.all())
 def test_scenarios(self):
  s=x.read('stress')
  self.assertEqual(len(s[~s.isolated]),1512)
  self.assertEqual(len(s[s.isolated]),252)
  self.assertEqual(len(self.l),126)
 def test_entry_order(self):
  z=self.t[self.t.variant.isin(['V4','V5','V6','V8','V9','V15','V17','V18','V20'])]
  self.assertTrue(((z.i>=1)&(z.i<=5)).all())
  self.assertTrue((self.l[~self.l.variant.isin(['V19'])].early==0).all())
 def test_curves(self):
  keys=['cohort','parent','variant']
  dd=x.read('mtm_path').groupby(keys).drawdown.max()
  ref=self.l.set_index(keys).mtm_dd.reindex(dd.index)
  np.testing.assert_allclose(dd,ref,atol=.005)
  delta=x.read('timing_attribution').groupby(keys).delta.sum()
  np.testing.assert_allclose(delta,self.l.set_index(keys).delta.reindex(delta.index),atol=.005)
 def test_exits(self):
  z=self.l[self.l.variant.isin(['V10','V11','V12'])]
  self.assertTrue((z.trades==z.common_n).all())
 def test_matched(self):
  d=x.read('feature_coverage')
  self.assertTrue((d.matched==(d.missing==0)).all())
if __name__=='__main__':unittest.main()
