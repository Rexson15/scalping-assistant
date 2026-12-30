"""Automated checks on the prepared Phase 6.8 research run."""
import unittest,sys
from datetime import date
import numpy as np
import kingmaker_phase6_8_pivot_research as k
class PivotTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  if not hasattr(k,'days'):
   k.out=sorted(p for p in k.root.glob('kingmaker_phase6_8_*') if (p/'prepared.tmp').exists())[-1]
   k.load()
  cls.L=k.read('complete_leaderboard')
  cls.T=k.read('trade_ledger')
  cls.P=k.read('daily_pivot_calculations')
  cls.S=k.read('session_coverage')
 def test_pivot(self):
  x=self.P.dropna(subset=['P'])
  np.testing.assert_allclose(x.P,(x.H+x.L+x.C)/3)
  np.testing.assert_allclose(x.R1,2*x.P-x.L)
  np.testing.assert_allclose(x.S1,2*x.P-x.H)
 def test_calendar(self):
  for t,y in [('2026-11-25','2026-11-23'),('2026-12-21','2026-12-18'),('2026-11-11','2026-11-09')]:self.assertEqual(str(k.previous(date.fromisoformat(t))),y)
 def test_boundary(self):
  x=self.S.query("cohort=='C' and eligible")
  self.assertTrue(x.actual_prior.all())
  self.assertEqual(set(x[x.day=='2026-11-16'].prior),{'2026-11-13'})
 def test_missing(self):
  self.assertNotIn('2026-12-21',k.days['C'])
  self.assertNotIn('2026-12-09',k.days['A'])
  self.assertNotIn('2026-12-14',k.days['C'])
 def test_open(self):
  self.assertEqual(k.opening([2,4,5,11],20,15),5)
  self.assertEqual(k.opening([-3,-2,-1,-4],20,15),-1)
 def test_open_timing(self):
  self.assertTrue(np.isnan(k.opening([1,2,3],10,15)))
  self.assertTrue(np.isnan(k.opening(list(range(6)),25,30)))
  for a in k.bykey.values():
   if a.hit['V4']:self.assertGreater(a.start,15)
   if a.hit['V5']:self.assertGreater(a.start,30)
 def test_rolling(self):
  self.assertEqual(k.rolling(list(range(20))+[500],20),19)
  self.assertTrue(np.isnan(k.rolling([1]*22,19)))
 def test_swing(self):
  x=[1,3,9,5,2,10]
  self.assertTrue(np.isnan(k.swing(x,3)))
  self.assertEqual(k.swing(x,4),9)
  self.assertEqual(k.swing(x[:5],4),k.swing(x,4))
 def test_atr(self):
  bars=[dict(high=4,low=1,close=3)]*14+[dict(high=9,low=8,close=8)]
  a=k.v.p._atr(bars,14)
  self.assertIsNone(a[12]);self.assertEqual(a[13],3);self.assertAlmostEqual(a[14],45/14)
 def test_near(self):
  self.assertFalse(k.flags(5,9,[10]*7,4)['V9'])
  self.assertTrue(k.flags(5,9.01,[10]*7,4)['V9'])
 def test_or(self):
  for a in k.bykey.values():
   self.assertEqual(a.hit['V7'],a.hit['V0'] or a.hit['V4'])
   self.assertEqual(a.hit['V11'],a.hit['V0'] or a.hit['V6'])
 def test_fallback(self):
  for i,m in enumerate([45,75,105,165,75],1):
   x='F'+str(i)
   self.assertFalse(k.flags(m-5,5,[9,9,9,3,9,9,9],1)[x])
   self.assertTrue(k.flags(m,5,[9,9,9,3,9,9,9],1)[x])
 def test_priority(self):
  rows,_=k.replay('C','T10','V1')
  arr=k.sig['C','2026-11-05']
  self.assertEqual(arr[0].t,arr[1].t)
  self.assertEqual(rows[arr[0].day]['index'],'NIFTY')
 def test_daily(self):
  self.assertFalse(self.T.duplicated(['cohort','strategy','variant','day']).any())
 def test_lots(self):
  self.assertTrue((self.T.quantity==self.T['index'].map(dict(NIFTY=130,SENSEX=40))).all())
 def test_expiry(self):
  self.assertEqual(k.limit('2026-11-19'),7000)
  self.assertEqual(k.limit('2026-11-20'),10000)
  self.assertFalse(((self.T.dte==0)&(self.T['index']=='SENSEX')).any())
 def test_stop(self):
  z=k.replay('A','T10','V0')[0]['2026-11-19']
  self.assertEqual(z['net'],-7731.19)
  self.assertEqual(z['index'],'NIFTY')
  self.assertGreater(z['overshoot'],700)
  self.assertEqual(z['exit'],z['breach']+k.M)
 def test_cash(self):
  self.assertTrue((self.L.required<=100000).all())
  self.assertTrue((k.read('execution_stress_matrix').required<=100000).all())
 def test_price(self):
  for invalid in [0,-1,np.nan]:
   with self.assertRaises(ValueError):k.h.price(invalid,.0025,True,.05)
  self.assertFalse(k.read('contract_audit').missing.any())
 def test_delay(self):
  a=k.sig['A','2026-11-19'][0]
  z,_=k.trade('A',a.key,'T10',.005,2,'mixed')
  self.assertEqual(z['entry'],a.t+2*k.M)
  self.assertEqual(z['buy'],k.h.price(a.open[2],.005,True,.05))
  self.assertLessEqual(z['exit'],a.times[-1])
 def test_causal(self):
  for a in k.bykey.values():
   self.assertEqual(a.times[0],a.t)
   self.assertEqual(a.volprev[1],a.volume[0])
   self.assertEqual(a.hit['V0'],a.info['distance']<0)
   self.assertEqual(a.hit['V9'],a.info['distance_ATR']<.25)
 def test_preserved(self):
  frozen=k.json.loads((k.out/'research_configuration.json').read_text())
  self.assertEqual(frozen['hashes'],k.inventory())
  self.assertEqual((k.out/'frozen.sha256').read_text(),k.digest(k.out/'research_configuration.json'))
  self.assertEqual(frozen['rules'],k.rules)
 def test_baselines(self):
  self.assertTrue((k.read('baseline_reconciliation').difference.abs()<.005).all())
 def test_grid(self):
  self.assertEqual(len(k.read('execution_stress_matrix')),2*3*18*15)
  self.assertEqual(len(k.read('bootstrap_results')),2*18*3)
 def test_days(self):
  self.assertEqual(len(k.read('all_74_blocked_candles')),74)
  self.assertEqual(k.read('deduplicated_signal_episodes')['count'].sum(),74)
  self.assertEqual(len(k.read('no_trade_day_forensics')),6)
 def test_bookkeeping(self):
  self.assertTrue((self.T.gross-self.T.fees-self.T.net).abs().max()<.006)
  self.assertTrue((self.T.exit.str[11:16]<='15:20').all())
  self.assertTrue((self.T.entry.str[11:16]<'14:45').all())
 def test_paired(self):
  for _,block in self.L.groupby(['cohort','strategy']):
   np.testing.assert_allclose(block.net-block[block.variant=='V0'].net.iloc[0],block.changed_delta+block.inactive_profit,atol=.001)
if __name__=='__main__':unittest.main()
