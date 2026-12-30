import unittest
import numpy as np
import kingmaker_phase6_10_probability_research as q
class Study(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  if not q.out:
   q.out=sorted(p for p in q.Path('data').glob('kingmaker_phase6_10_*') if (p/'complete_leaderboard.csv').exists())[-1]
   q.load();q.init()
  cls.tr=q.read('peak_profit_capture')
  cls.L=q.read('complete_leaderboard')
  cls.a=q.x.sig['C','2026-11-05'][0]
  cls.df=q.pd.DataFrame(dict(open=[2]*5,high=[3,4,4,5,4],low=[1,2,1,1,2],close=[2.1]*5,atr=[1]*5))
 def test_colour(self):self.assertEqual(q.colour(np.array([1,1,1]),np.array([2,0,1])).tolist(),[1,-1,0])
 def test_higher(self):self.assertTrue(q.events(self.df,1)['up_only'][0])
 def test_lower(self):
  df=self.df.copy();df.loc[2,'high']=3
  self.assertTrue(q.events(df,1)['down_only'][1])
 def test_both(self):self.assertTrue(q.events(self.df,1)['both'][1])
 def test_neither(self):self.assertTrue(q.events(self.df,1)['neither'][3])
 def test_ambiguous(self):
  a=self.df.copy();a.loc[1,'low']=0
  y=q.events(a,1)
  self.assertTrue(y['atr_ambiguous'][0]);self.assertFalse(y['atr_up_first'][0])
 def test_failed(self):
  s,n,*_=q.history(np.array([1,0,0]),np.ones(3),1,250,np.ones(3,bool))
  self.assertEqual(n.tolist(),[0,1,2]);self.assertLess((s[2]+1)/(n[2]+2),(s[1]+1)/(n[1]+2))
 def test_denominator(self):
  self.assertEqual(q.history(np.ones(4),np.array([1,-1,0,1]),1,0,np.ones(4,bool))[1][-1],1)
 def test_window(self):
  s,n,*_=q.history(np.array([1,0,0,0]),np.ones(4),1,2,np.ones(4,bool))
  self.assertEqual((s[-1],n[-1]),(0,2))
 def test_maturity(self):
  s,n,*_=q.history(np.ones(6),np.ones(6),3,50,np.ones(6,bool))
  self.assertEqual(n.tolist(),[0,0,0,1,2,3])
 def test_boundary(self):
  y=np.ones(4);self.assertEqual(q.history(y,y,1,50,np.array([1,0,1,0],bool))[1][2],1)
 def test_minimum(self):
  a=self.a;n=q.get('C',a,a.start,5).up_n
  self.assertIsNone(q.prob('C',a.key,a.start,5,n+1))
  self.assertIsNotNone(q.prob('C',a.key,a.start,5,n))
  self.assertEqual(q.entry('C',a,'P4',99999),(0,'fallback'))
 def test_ci(self):
  l,u=q.wilson(5,10)
  self.assertAlmostEqual(l,.2366,3);self.assertAlmostEqual(u,.7634,3)
 def test_ATR(self):
  z=q.v.p._atr([dict(high=5,low=2,close=3)]*14+[dict(high=10,low=9,close=9)],14)
  self.assertIsNone(z[12]);self.assertEqual(z[13],3);self.assertAlmostEqual(z[-1],46/14)
 def test_prefix_probability(self):
  df=q.read('historical_probability_predictions')
  df=df.query("sample=='C' and frame==5 and index=='NIFTY'") if False else df[(df['sample']=='C')&(df.frame==5)&(df['index']=='NIFTY')]
  for H in [1,3,10]:
   for length in [len(df),850]:
    sub=df.iloc[:length]
    y=q.events(sub,H)['up'];d=sub.day.values
    valid=(d==np.roll(d,-H))&(np.roll(sub.m.values,-H)==sub.m.values+5*H)
    s,n,*_=q.history(y,sub.colour.values,H,250,valid)
    if length>850:target=s[:850],n[:850]
    else:
     np.testing.assert_array_equal(s,target[0]);np.testing.assert_array_equal(n,target[1])
     if H==1:np.testing.assert_array_equal(s,sub.up_s)
 def test_truncate_trade(self):
  import copy
  c='C';n='T10';u='E3'
  rows,_=q.replay(c,n,u)
  day,z=next((d,w) for d,w in rows.items() if w['reason']=='probability')
  a=q.x.lookup[c,z['key']];old=q.records
  decision=q.entry(c,a,'P2',30)
  original=q.exit_at(c,n,a.key,.0025,0,0,30)[u]
  try:
   q.records={t:w for t,w in old.items() if t[2]<day or (t[2]==day and t[4]<=z['finish'])}
   q.prob.cache_clear();q.exit_at.cache_clear()
   self.assertEqual(decision,q.entry(c,a,'P2',30))
   shorter=copy.copy(a)
   for f in ['open','high','low','close','volume','times']:setattr(shorter,f,getattr(a,f)[:z['j']+1])
   q.x.lookup[c,a.key]=shorter
   from unittest.mock import patch
   parent=q.x.simulate(c,a.key,n,0,.0025,0,0).copy()
   parent['j']=z['j']+1
   with patch.object(q.x,'simulate',return_value=parent):
    self.assertEqual(q.exit_at(c,n,a.key,.0025,0,0,30)[u],original)
    actual=q.protect(c,n,shorter,parent,u,.0025,0,0,0,30)
    self.assertEqual((actual['exit'],actual['net']),(z['exit'],z['net']))
  finally:
   q.records=old;q.x.lookup[c,a.key]=a;q.prob.cache_clear();q.exit_at.cache_clear()
 def test_entry(self):
  a=self.a;p=q.prob('C',a.key,a.start)
  self.assertEqual(q.entry('C',a,'P4',30)[1]=='',p[0]>=.70)
 def test_exit(self):
  common=((.3,.7,-.4),(.6,.4,.2),.2,True,True,True,.25,.2,.5,200,100,True)
  self.assertTrue(q.exit_condition('E3',*common));self.assertFalse(q.exit_condition('E4',*common))
  self.assertTrue(q.exit_condition('E8',*common))
 def test_delay(self):
  z=q.replay('C','T10','P0',.0025,1,0,0)[0]['2026-11-05']
  self.assertEqual(z['i'],1)
 def test_late_exit(self):
  a=q.replay('C','T10','E3')[0];b=q.replay('C','T10','E3',.0025,0,0,1)[0]
  for d,z in a.items():self.assertTrue(0<=(b[d]['exit']-z['exit'])/q.M<=1)
 def test_daily(self):
  self.assertFalse(self.tr.duplicated(['sample','parent','rule','day']).any())
  self.assertTrue((self.tr.lots==2).all())
  self.assertTrue((self.tr.exit.str[11:16]<='15:20').all())
 def test_cash(self):
  self.assertEqual(q.x.fill_ok(self.a,0,1,.0025),'cash')
  self.assertLessEqual(self.L.required.max(),100000)
 def test_expiry(self):
  self.assertFalse(((self.tr['index']=='SENSEX')&(self.tr.dte==0)).any())
  self.assertEqual(q.k.limit('2026-11-19'),7000)
 def test_overshoot(self):
  z=q.replay('C','T10','P0')[0]['2026-11-19']
  self.assertEqual(z['net'],-7731.19);self.assertAlmostEqual(z['overshoot'],731.19)
 def test_grid(self):
  self.assertEqual(len(self.L),198)
  self.assertEqual(len(q.read('execution_stress_matrix')),198*18)
  self.assertEqual(len(q.read('paired_bootstrap_results')),198*3)
 def test_parent(self):
  self.assertTrue(q.read('baseline_reconciliation').passed.all())
  self.assertLess((self.tr.net-self.tr.gross+self.tr.fees).abs().max(),.006)
 def test_preservation(self):
  p=q.out/'research_configuration.json'
  self.assertEqual(q.x.hashfile(p),(q.out/'frozen.sha256').read_text())
  self.assertEqual(q.inputs(),q.json.loads(p.read_text(encoding='utf8'))['inputs'])
if __name__=='__main__':unittest.main()
