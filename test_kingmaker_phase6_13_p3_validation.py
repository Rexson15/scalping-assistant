import unittest,os
from kingmaker_phase6_13_p3_validation import *
from kingmaker_phase7_paper_shadow import Shadow,rule_d
from types import SimpleNamespace as NS
from unittest.mock import patch
def event(t,kind,**kw):
 stamp='2026-12-28T'+t+'+05:30'
 return dict(type=kind,exchange=stamp,receipt=stamp,processed=stamp,**kw)
def shadow():
 engine=Shadow()
 engine.event(event('09:30:00','signal',ranked=[dict(index='NIFTY',symbol='demo',sign_hint=-1,pivot=100,side='PE',tick=.05,lot=65,atr=1,sensex_expiry_day=False,expiry='2026-12-29')]))
 return engine
def quote(t):return event(t,'quote',symbol='demo',bid=99,ask=100,bid_qty=200,ask_qty=200,last_completed_spot=100)
class Audit(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  r.out=Path(os.environ.get('P3_RUN','data/validation_613_20261229_022058_621577'))
  cls.a=read('all_signal_revalidation')
 def test_bench(self):self.assertEqual(read('baseline_reconciliation').matched.sum(),89)
 def test_pivots(self):self.assertTrue(self.a.pivot_match.all())
 def test_side(self):self.assertTrue(valid(-1,99,100) and valid(1,101,100))
 def test_equal(self):self.assertFalse(valid(1,100,100))
 def test_missing(self):self.assertFalse(valid(-1,np.nan,100))
 def test_time(self):
  f=self.a.dropna(subset=['T6']);self.assertTrue((pd.to_datetime(f.T6)-pd.to_datetime(f.T3)==M).all())
 def test_same_print(self):
  b=shadow();b.event(event('09:30:01','spot',index='NIFTY',price=99));b.event(quote('09:30:01'))
  self.assertFalse(b.accounts['C5']['position'])
 def test_selection(self):
  with patch.object(x,'fill_ok',return_value=''),patch('kingmaker_phase6_13_p3_validation.edge',side_effect=[.1,.2]):
   self.assertEqual(priority([1,2],True,1e5,.0025),[2,1])
 def test_replacement(self):
  z=read('all_rejected_entries')
  self.assertEqual(z.replacement_entry.iloc[0],nov+' 12:01:00')
  self.assertTrue(pd.isna(z.replacement.iloc[1]))
 def test_no_reentry(self):self.assertFalse(read('trades').duplicated(['strategy','day']).any())
 def test_atr(self):self.assertTrue(active(16,1,15) and not active(17,1,15))
 def test_st9(self):
  c=np.r_[np.arange(16.),np.arange(16.,0,-1)]
  self.assertEqual(r.st(c+1,c-1,c,7,2)[1][-1],-1)
 def test_rule_d(self):
  self.assertTrue(rule_d(100,[151,150,148,145],[150,148,142,140]))
  self.assertFalse(rule_d(100,[151,152,148,145],[150,148,142,140]))
 def test_funding(self):
  a=read('capital_requirements')
  self.assertTrue((a.need<=a.capital).all())
 def test_daily(self):self.assertEqual([k.limit(nov),k.limit(day)],[7000,10000])
 def test_latency(self):
  b=shadow();b.event(quote('09:30:02'));self.assertFalse(b.accounts['C4']['position'])
  b.event(quote('09:31:01'));self.assertTrue(b.accounts['C4']['position'])
 def test_counterfactual(self):
  b=shadow();b.event(event('09:30:01','spot',index='NIFTY',price=101));b.event(quote('09:31:01'))
  account=next(k for k in b.accounts if k.startswith('CF'))
  self.assertTrue(b.accounts[account]['position'])
  b.event(quote('15:20:00'))
  self.assertTrue(b.accounts[account]['cash']<100000 and b.accounts['C5']['cash']==100000)
 def test_prefix(self):
  self.assertTrue(self.a[['atr_match','contract_match','signal_match','observation_match']].all().all())
  self.assertTrue(read('prefix_exit_checks').match.all())
  self.assertTrue(self.a[self.a.day!=day].edge_match.all())
 def test_virtual(self):
  b=shadow();b.accounts['C2']['cash']=100
  self.assertEqual(b.accounts['C4']['cash'],100000)
 def test_preserved(self):
  for p,d in json.loads((r.out/'p3_configuration.json').read_text(encoding='utf8'))['hashes'].items():self.assertEqual(sha(Path(p)),d)
if __name__=='__main__':unittest.main()
