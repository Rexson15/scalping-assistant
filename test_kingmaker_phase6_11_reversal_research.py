import unittest,os
from kingmaker_phase6_11_reversal_research import *
class Research(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.path=Path(os.environ.get('REV_RUN','data/reversal_611_20261228_214440_095072'))
  cls.tr=pd.read_csv(cls.path/'trade_details.csv')
  cls.m=pd.read_csv(cls.path/'dec28_minute_by_minute.csv')
  cls.t=pd.read_csv(cls.path/'dec28_reversal_timeline.csv').set_index('rule')
 def test_baseline(self):
  b=self.tr.query("variant=='H0'").groupby('parent').net.sum()
  self.assertEqual(b.round().to_dict(),{'C11':98927,'C11 S3':111385,'P6-R':64082,'T10 V2':87252})
 def test_timestamp(self):self.assertTrue((pd.to_datetime(self.m.completed)-pd.to_datetime(self.m.bar)==M).all())
 def test_supertrend(self):self.assertTrue(pd.read_csv(self.path/'supertrend_implementation_audit.csv').match.all())
 def test_direction(self):
  c=np.r_[np.arange(30.),np.arange(30.,0,-1)]
  d=st(c+1,c-1,c)[1]
  self.assertEqual((d[9],d[-1]),(1,-1))
 def test_prefix(self):
  c=self.m.close.values
  self.assertTrue(np.allclose(st(c+1,c-1,c)[0][:70],st(c[:70]+1,c[:70]-1,c[:70])[0],equal_nan=True))
 def test_frames(self):
  for f in [3,5]:
   change=self.m['ST'+str(f)].diff().fillna(0)!=0
   self.assertTrue(((np.where(change)[0]+1)%f==0).all())
 def check(self,key,mask):
  b=self.m[self.m.bar>=day+' 09:30:00']
  found=b[mask(b)].completed
  self.assertEqual(self.t.at[key,'detected'],found.iloc[0] if len(found) else 'NOT TRIGGERED')
 def test_pivot(self):self.check('I1',lambda b:b.close>b.S1)
 def test_candle(self):self.check('I6',lambda b:b.close>self.m.high.iloc[10:15].max())
 def test_rsi(self):self.check('I8',lambda b:(b.rsi>50)&(b.rsi.shift()<=50))
 def test_premium(self):self.check('P10',lambda b:b.option_low<=239.9*.9)
 def test_arm(self):
  b=self.m.iloc[15:]
  self.check('EP1',lambda b:(b.option_high.cummax().shift()>=239.9*1.05)&(b.option_low<=239.9))
 def test_multiple(self):
  self.check('M2_1',lambda b:((b.close>b.S1).astype(int)+(b.close>b.lower)+(b.rsi>50)+(b.close>self.m.high.iloc[10:15].max()))>=2)
 def test_swing(self):
  a=swing(np.array([1,2,5,3,1]))[0]
  self.assertTrue(np.isnan(a[3]) and a[4]==5)
 def test_stop(self):self.assertAlmostEqual(self.t.at['daily','net'],-10864.47)
 def test_missing(self):
  with self.assertRaises(ValueError):ag.fill(type('A',(),dict(open=[np.nan]))(),dict(j=1),0,'stop')
 def test_ambiguous(self):
  hi=np.array([110.,103]);lo=np.array([90.,95])
  self.assertEqual(first(lag(hi>=105)&(lo<=100)),1)
 def test_fees(self):
  q=self.tr
  qty=np.where(q.symbol.str.startswith('NIFTY'),130,40)
  self.assertTrue(np.allclose((q.sell-q.buy)*qty-q.fees,q.net,atol=.011))
 def test_latency(self):
  q=self.tr[self.tr.changed]
  self.assertTrue((q.detected==q.exit).all())
  self.assertTrue((q.exit>q.entry).all())
 def test_cap(self):self.assertFalse(self.tr.duplicated(['parent','variant','day']).any())
 def test_preserved(self):
  for p,d in json.loads((self.path/'research_configuration.json').read_text(encoding='utf8'))['hashes'].items():self.assertEqual(sha(Path(p)),d)
if __name__=='__main__':unittest.main()
