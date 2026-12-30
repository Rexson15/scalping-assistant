"""Phase 6.6 tests. Run as part of the research or via unittest."""
import copy,unittest,tempfile,json
import numpy as np
import kingmaker_phase6_6_h2_research as j

class H2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(j,'reference'):
            cls.work=tempfile.TemporaryDirectory()
            cls.addClassCleanup(cls.work.cleanup)
            j.out=j.Path(cls.work.name)/'tests'
            j.register();j.prepare(j.f.k.prepare());j.reconcile();j.forensics()
        cls.a=j.p.pool[0]
        cls.groups={n:c for d in j.groups().values() for n,c in d.items()}
    def replay(self,n,**kw):return j.run(self.groups[n],**kw)[0]
    def test_reference(self):
        check=j.read('baseline_reconciliation')
        self.assertEqual(len(check),42)
        self.assertAlmostEqual(check.iloc[0].net,191141.47)
        self.assertAlmostEqual(check.iloc[0].mtm_dd,41838.31)
    def test_pivot(self):
        a=self.a
        self.assertTrue(np.array_equal(a.conditions[2],a.sign*(a.bars5.close.values-a.pivot)<0))
    def test_invalidation(self):
        a=self.a
        self.assertTrue(np.array_equal(a.conditions[3],a.sign*(a.adverse-a.signal_edge)<0))
    def test_confirm(self):
        self.assertEqual(j.first_sequence([5,10,15,20],[True,False,True,True],2,0),20)
        self.assertIsNone(j.first_sequence([5],[True],1,1))
    def test_atr(self):
        a=next(a for a in j.p.pool if 14 in a.preatr)
        r=[a.candles[a.t-j.M*i] for i in range(15,0,-1)]
        tr=[max(float(y['high'])-float(y['low']),abs(float(y['high'])-float(x['close'])),abs(float(y['low'])-float(x['close']))) for x,y in zip(r,r[1:])]
        self.assertAlmostEqual(np.mean(tr),a.preatr[14])
    def test_activation(self):
        self.assertEqual(j.lock_level(100,101,119,.05,'A'),0)
        self.assertEqual(j.lock_level(100,101,120,.05,'A'),101)
    def test_progression(self):self.assertEqual([j.lock_level(100,101,x,.05,'B') for x in (120,130,140,150)],[105,110,120,120])
    def test_monotonic(self):
        for k in 'ABC':
            levels=[j.lock_level(100,101,x,.05,k) for x in range(100,220)]
            self.assertEqual(levels,sorted(levels))
    def test_gap(self):
        a=copy.deepcopy(self.a);a.open[1]=76;a.low[1]=70
        self.assertEqual(j.hit(a,1,0,90),1)
        self.assertLess(j.h.price(a.open[1],.0025,False,.05),76)
    def test_ambiguous(self):
        a=copy.deepcopy(self.a)
        a.open[:3]=[100,112,94];a.high[:3]=[130,112,96];a.low[:3]=[85,103,90]
        z=j.order(a,self.groups['ProgB'],0,0,0,2)
        self.assertTrue(z['ambiguous'] and z['j']==2)
    def test_correlated(self):
        rows=self.replay('C3')
        self.assertFalse(any(w['entry']<=z['entry']<w['exit'] and w['side']==z['side'] and w!=z for z in rows for w in rows))
    def test_reduction(self):
        rows=self.replay('C4')
        self.assertEqual([z['lots'] for z in rows[:2]],[2,1])
    def test_c11(self):
        rows=self.replay('C11')
        for z in rows:
            for w in rows:
                if w!=z and w['side']==z['side'] and w['entry']<=z['entry']<w['exit']:
                    self.assertLess(w['entry'],z['entry'])
                    a=j.p.lookup[w['key']]
                    self.assertGreaterEqual(j.mark(w,a.close[z['start']-a.start-1]),0)
    def test_reentry(self):
        self.assertFalse(any(z['reentry'] for z in self.replay('C6')))
        self.assertFalse(any((z['prior_net'] or 0)<0 for z in self.replay('R2')))
    def test_daily(self):
        rows,events,_=j.run(self.groups['Loss5000'])
        self.assertTrue(any(e['overshoot']>0 for e in events))
        self.assertTrue(all(z['entry']<e['time'] for e in events for z in rows if z['day']==e['day']))
    def test_peak(self):
        rows,events,_=j.run(self.groups['Peak10000_25'])
        self.assertTrue(events and all(e['peak']>=10000 and e['mark']<=.75*e['peak'] for e in events))
    def test_cash(self):
        for name in ['C11','C7','H2']:
            self.assertFalse(self.replay(name,cash=1))
            self.assertLessEqual(max(j.p.path(self.replay(name,cash=50000))['cash_used']),50000.01)
    def test_delays(self):
        rows=self.replay('E2_1',i=1,d=2)
        self.assertTrue(all(z['entry']==z['signal']+j.M and z['exit']==min(z['decision']+2*j.M,z['entry'].replace(hour=15,minute=20)) for z in rows))
    def test_missing(self):
        with self.assertRaises(ValueError):j.h.price(np.nan,.0025,False,.05)
        self.assertTrue(all(14 in j.p.lookup[z['key']].preatr for z in self.replay('Opt14x2')))
    def test_charges(self):
        for z in self.replay('H2'):
            self.assertGreater(z['entryfee']+z['exitfee'],0)
            self.assertGreater(z['raw'],z['sell'])
            self.assertAlmostEqual(z['net'],(z['sell']-z['buy'])*z['quantity']-z['entryfee']-z['exitfee'],places=2)
    def test_no_future(self):
        a=copy.deepcopy(self.a)
        c=self.groups['E1_1']
        z=j.order(a,c,0,0,.0025,2)
        a.high[z['j']:]=1e7;a.close[z['j']:]=.01
        w=j.order(a,c,0,0,.0025,2)
        self.assertEqual((z['exit'],z['net']),(w['exit'],w['net']))
    def test_reconstruction(self):
        x=j.read('drawdown_contributors')
        self.assertAlmostEqual(x[x.name=='H2'].contribution.sum(),41838.31)
    def test_integrity(self):
        old=json.loads((j.out/'research_configuration.json').read_text())['hashes']
        new=j.g.hashes()
        self.assertTrue(all(new[k]==w for k,w in old.items()))
