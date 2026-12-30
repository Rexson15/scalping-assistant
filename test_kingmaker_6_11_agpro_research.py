import unittest,os
from types import SimpleNamespace as NS
from kingmaker_6_11_agpro_research import *
class Checks(unittest.TestCase):
 def setUp(self):
  self.levels=dict(U=100,invalid=90,TP1=110,R=10,status='absent')
  self.t=datetime(2026,1,1,9,15)
  self.b=pd.DataFrame(dict(timestamp=[str(self.t+(i+1)*5*M) for i in range(80)],high=102.,low=98.,close=100.))
 def test_prefix_and_confirm(self):
  b=self.b
  b.loc[15,'low']=92.
  before=anchors(b,self.t+125*M,1,100)
  self.assertEqual(before['status'],'absent')
  t=self.t+130*M
  r=anchors(b,t,1,100)
  self.assertEqual(r['swing'],92)
  b.loc[26:,'low']=80
  self.assertEqual(anchors(b,t,1,100)['swing'],92)
  self.assertEqual(r['atr'],anchors(b.iloc[:26],t,1,100)['atr'])
 def test_wilder(self):
  self.assertEqual(anchors(self.b,self.t+100*M,1,100)['atr'],4)
 def test_frozen_mirror(self):
  L=self.levels.copy()
  self.assertEqual(trigger([103,90],L,1,'A1'),trigger([97,110],dict(L,invalid=110),-1,'A1'))
  self.assertEqual(self.levels,L)
 def test_next_bar(self):
  self.assertEqual(trigger([110,100],self.levels,1,'A3'),(1,'U floor'))
  self.assertEqual(trigger([120,110],self.levels,1,'A4'),(1,'TP1 floor'))
  self.assertIsNone(trigger([110,120,150],self.levels,1,'A4')[0])
 def test_missing(self):
  with self.assertRaises(ValueError):trigger([np.nan],self.levels,1,'A1')
  self.assertIsNone(trigger([80],self.levels,1,'A2')[0])
 def test_proof(self):
  check=lambda b:proof(b,self.t,1,self.levels)
  self.assertEqual(check(self.b),'timeout')
  self.assertEqual(check(self.b[:59]),'unavailable')
  self.b.loc[0,['high','low']]=[112,88]
  self.assertEqual(check(self.b),'ambiguous')
  self.assertEqual(proof(self.b,self.t+M,1,self.levels),'timeout')
 def test_no_double_exit(self):
  z={'j':1}
  self.assertEqual(fill(None,z,1,'ATR'),z)
  self.assertEqual(fill(None,z,2,'ATR'),z)
 def test_gap_costs(self):
  a=NS(q=130,open=[100,75],volume=[200,200],times=[self.t,self.t+M],tick=.05,start=0,idx='NIFTY')
  z=dict(i=0,j=2,quantity=130,rate=.0025,entryfee=40,buy=100)
  w=fill(a,z,1,'ATR')
  self.assertEqual(w['raw'],75)
  self.assertLess(w['sell'],75)
  self.assertLess(w['net'],-3290)
  self.assertEqual(z['j'],2)
  a.open[1]=np.nan
  with self.assertRaises(ValueError):fill(a,z,1,'ATR')
class Archive(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.folder=Path(os.environ.get('AGPRO_RUN','data/agpro_611_20261228_213628_551157'))
  cls.df=pd.read_csv(cls.folder/'trades.csv')
 def test_same_entries(self):
  b=self.df.groupby(['parent','bp','lag','day'])
  self.assertEqual(len(b),288)
  self.assertTrue((b.variant.nunique()==5).all())
  self.assertTrue((b[['entry','symbol','qty','buy','U','atr','swing']].nunique()<=1).all().all())
  self.assertTrue((self.df.exit<=self.df.base_exit).all())
 def test_preservation(self):
  for z in pd.read_csv(self.folder/'preservation.csv').itertuples():self.assertEqual(sha(Path(z.path)),z.sha256)
 def test_costs(self):
  self.assertTrue(np.allclose(self.df.gross-self.df.fees,self.df.net,atol=.01,rtol=0))
 def test_reconciliation(self):
  b=pd.read_csv(self.folder/'reconciliation.csv')
  self.assertEqual(len(b),100)
  self.assertTrue(b.matched.all())
  self.assertTrue((self.df.query("day=='2026-12-28' and variant=='A0' and lag==0 and bp==25").net==-10864.47).all())

