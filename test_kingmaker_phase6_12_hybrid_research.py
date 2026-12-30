import unittest,os
from kingmaker_phase6_12_hybrid_research import *
from types import SimpleNamespace as NS
from unittest.mock import patch
class Hybrid(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.path=Path(os.environ.get('HYBRID_RUN','data/hybrid_612_20261229_011941_861276'))
  r.out=cls.path;cls.t=read('peak_profit_capture');cls.a=read('complete_leaderboard').set_index('strategy')
 def test_base(self):
  self.assertEqual(len(read('baseline_reconciliation')),144)
  self.assertEqual(self.a.at['V0','net'],117196.16)
 def test_atr(self):
  c=np.arange(16.)
  self.assertEqual(r.atr(c+1,c-1,c)[14],2)
  self.assertEqual(self.a.at['T10 ATR','net'],98676.16)
 def test_st9(self):
  c=np.r_[np.arange(20.),np.arange(20.,0,-1)]
  self.assertEqual(r.st(c+1,c-1,c,7,2)[1][-1],-1)
 def test_selection(self):
  with patch.object(x,'fill_ok',return_value=''),patch.object(y,'prob',side_effect=[(0,0,-1),(0,0,1)]):
   self.assertEqual(choose([NS(key=j,start=1) for j in [1,2]],1,100000,.0025)[0].key,2)
 def test_activation(self):
  self.assertEqual(self.a.at['V1','net'],127057.17)
  self.assertEqual(read('all_18_trade_forensics').triggered.sum(),3)
 def test_cutoff(self):self.assertFalse(allowed('V14',16,0))
 def test_time(self):self.assertTrue(allowed('V10',15,0) and not allowed('V10',16,0))
 def test_gain(self):self.assertFalse(allowed('V2',1,10))
 def test_progressive(self):
  for u in ['D1','D2']:self.assertTrue((np.diff(distance(u,np.arange(60)))<=0).all())
 def test_pivot(self):self.assertFalse(pivot(-1,25179.20,25179.016))
 def test_priority(self):
  self.assertEqual(decide(10,10,10),(10,'parent'))
  self.assertEqual(decide(10,9,8),(8,'ATR'))
 def test_gap(self):
  z=self.t.query("strategy=='V1' and day=='2026-12-28'").iloc[0]
  self.assertEqual((z.sell,z.net),(209.9,-4013.66))
 def test_ambiguous(self):self.assertEqual(r.lag(np.array([True,True])).tolist(),[False,True])
 def test_delay(self):self.assertEqual(self.a.at['V0','stress'],94259.58)
 def test_cash(self):self.assertTrue((read('capital_requirements').need<=read('capital_requirements').capital).all())
 def test_daily(self):self.assertEqual((k.limit('2026-12-24'),k.limit(day)),(7000,10000))
 def test_once(self):self.assertFalse(self.t.duplicated(['strategy','day']).any())
 def test_size(self):
  z=self.t.dropna(subset=['symbol'])
  self.assertTrue((z.quantity==np.where(z['index']=='NIFTY',130,40)).all())
 def test_costs(self):
  z=self.t.dropna(subset=['symbol'])
  self.assertTrue(np.allclose(z.net,(z.sell-z.buy)*z.quantity-z.fees,atol=.01))
 def test_prefix(self):
  c=np.arange(50.)
  self.assertTrue(np.allclose(r.atr(c+1,c-1,c)[:30],r.atr(c[:30]+1,c[:30]-1,c[:30]),equal_nan=True))
 def test_hashes(self):
  for p,d in json.loads((self.path/'research_configuration.json').read_text(encoding='utf8'))['hashes'].items():self.assertEqual(sha(Path(p)),d)
if __name__=='__main__':unittest.main()
