"""Offline functionality and archived replay checks for Phase 6.7."""
import unittest,tempfile,datetime as dt,numpy as np,copy
import kingmaker_phase6_7_atlb_research as k
class ATLB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(k,'controls'):
            cls.temp=tempfile.TemporaryDirectory()
            cls.addClassCleanup(cls.temp.cleanup)
            k.out=k.Path(cls.temp.name)/'run'
            k.register();k.prepare(k.f.k.prepare());k.reconcile();k.analyze()
    def bars(self,n=4):
        return [(dt.datetime(2026,11,2+day,9,15)+k.M*(5*i+5),101+i,98+i,100+i)
                for day in range(n) for i in range(75)]
    def test_pivot_delay(self):
        v=[1]*5+[9]+[1]*5
        self.assertFalse(k.pivot(v,9));self.assertTrue(k.pivot(v,10))
    def test_left_and_right_ties(self):
        self.assertFalse(k.pivot([1]*4+[9,9]+[2]*5,10))
        self.assertTrue(k.pivot([1]*5+[9,9]+[2]*4,10))
    def test_replacement_and_validation(self):
        line=(0,12,-1)
        self.assertIs(k.replace(line,(0,10),5,11,[0]*11,10),line)
        self.assertIsNone(k.replace(line,(0,10),5,9,[0]*10+[9],10))
        self.assertEqual(k.replace(line,(0,10),5,9,[0]*11,10),(5,9,-.2))
    def test_age(self):
        line=(1,200,-1)
        self.assertTrue(k.crossing(line,151,51,51)[1])
        self.assertEqual(k.crossing(line,152,50,53),(None,False))
    def test_first_cross_consumed(self):
        line=(5,9,-.25)
        self.assertFalse(k.crossing(line,9,10,9)[1])
        line,ok=k.crossing(line,9,8.25,9)
        self.assertTrue(ok);self.assertFalse(k.crossing(line,10,7,9)[1])
    def test_reference_exits(self):
        st=(1,0,100,95,5,False)
        self.assertEqual(k.reference_event(st,1,115,94),(None,'SL'))
        self.assertEqual(k.reference_event(st,1,111,96),(None,'TP2'))
        st,why=k.reference_event(st,1,106,99)
        self.assertEqual(why,'TP1');self.assertEqual(k.reference_event(st,2,109,99),(None,'BE'))
    def test_timeout(self):
        self.assertEqual(k.reference_event((-1,3,100,105,5,False),63,103,98),(None,'timeout'))
    def test_htf(self):
        x=list(k.indicator(self.bars()).values())
        self.assertEqual([r['ht_count'] for r in x[:5]],[0,0,0,0,1])
        self.assertEqual(x[75]['ht_count'],19)
        self.assertEqual(x[75]['ht_end'].strftime('%H:%M'),'15:30')
        self.assertEqual(x[201]['trend'],0);self.assertEqual(x[202]['ht_count'],51)
        self.assertTrue(all(not z['ht_end'] or z['ht_end']<=z['bucket'] for z in x))
    def test_htf_gap(self):
        b=self.bars(1);del b[1]
        self.assertEqual(list(k.indicator(b).values())[3]['ht_count'],0)
    def test_prefix(self):
        b=self.bars();x=k.indicator(b[:220])
        b[220:]=[(t,10000,1,7000) for t,h,l,c in b[220:]]
        y=k.indicator(b)
        for t in x:self.assertEqual(x[t],y[t])
    def test_wilder(self):
        x=list(k.indicator(self.bars(1)).values())
        self.assertIsNone(x[12]['atr']);self.assertEqual(x[13]['atr'],3)
    def test_mirror(self):
        self.assertEqual(k.levels(1,100,90,5),(89,11))
        self.assertEqual(k.levels(-1,100,110,5),(111,11))
        self.assertEqual(k.levels(-1,100,99,5),(105,5))
    def test_bounds(self):
        self.assertIsNone(k.levels(1,100,85,5))
        self.assertEqual(k.levels(1,100,86,5),(85,15))
        self.assertIsNone(k.levels(1,100,None,5))
    def test_conflict(self):
        self.assertEqual(k.resolve(89,122,90,110,120),('stop',True))
        self.assertEqual(k.resolve(91,122,90,110,120),('both',False))
    def test_preentry_range_ignored(self):
        a=copy.deepcopy(k.p.pool[0]);a.risk=10;a.atlb['close']=100;a.sign=1
        a.under=[(140,20)]+[(101,99)]*24
        z=dict(i=1,j=20,decision=a.times[20],quantity=130,reason='D')
        self.assertEqual(k.scheduling(a,z,5,0)[0],[(20,130,'D',20)])
    def test_stop_after_fill(self):
        a=copy.deepcopy(k.p.pool[0]);a.risk=10;a.atlb['close']=100;a.sign=1
        a.under=[(111,96)]*6+[(105,102)]*4+[(104,99)]*5
        z=dict(i=0,j=21,decision=a.times[20],quantity=130,reason='D')
        self.assertEqual(k.scheduling(a,z,4,1)[0],[(6,65,'TP1',5),(16,65,'entry_stop',15)])
    def test_partial_fees(self):
        x=k.run('T10',4)[0]
        self.assertTrue(any(z['partial'] for z in x))
        for z in x:
            self.assertEqual(sum(w['qty'] for w in z['legs']),z['quantity'])
            for w in z['legs']:
                self.assertEqual(w['fee'],k.g.fee(z['index'],w['sell'],w['qty'],False))
                self.assertLess(w['sell'],w['raw'])
            self.assertAlmostEqual(sum(w['proceeds'] for w in z['legs'])-z['debit'],z['net'],places=2)
    def test_missing(self):
        with self.assertRaises(ValueError):k.h.price(np.nan,.0025,False,.05)
    def test_t10(self):
        for v in range(10):
            rows=k.run('T10',v)[0]
            self.assertEqual(len(rows),len({z['day'] for z in rows}))
            self.assertTrue(all(z['quantity']==k.p.lookup[z['key']].q for z in rows))
    def test_c11(self):
        rows=k.run('C11',0)[0]
        self.assertEqual(rows[0]['index'],'NIFTY')
        for w in rows:
            for z in rows:
                if z!=w and z['entry']<=w['entry']<z['exit']:
                    self.assertFalse(k.correlated(k.p.lookup[w['key']],z))
    def test_p6_repeat(self):
        x=k.run('P6-R',0)[0]
        self.assertTrue(any(z['reentry'] for z in x))
        for z in x:
            self.assertFalse(any(z['index']==w['index'] and z['entry']<w['signal']<=z['exit'] for w in x))
    def test_flat(self):
        t=k.read('trades')
        self.assertTrue((t.exit.str[-8:]<='15:20:00').all())
        self.assertFalse(t.duplicated(['parent','variant','rate','entry_delay','exit_delay','key']).any())
    def test_reconciliation(self):
        x=k.read('reconciliation')
        self.assertEqual(len(x),33)
        self.assertTrue((x.filter(regex='_diff$').abs()<.011).all().all())
    def test_totals(self):
        self.assertEqual(len(k.read('stress_matrix')),330)
        self.assertEqual(len(k.read('comparison')),30)
    def test_preservation(self):
        self.assertEqual(k.inventory(),k.json.loads((k.out/'research_configuration.json').read_text())['hash'])
