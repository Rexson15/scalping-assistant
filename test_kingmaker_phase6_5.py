"""Functional tests. The research runner supplies the reconciled offline state."""
import unittest, math, copy, json, sqlite3
from datetime import datetime,timedelta,timezone
import kingmaker_phase6_5_paper_log as logger
import kingmaker_phase6_5_execution_research as h

class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(h.p,'pool'):
            import tempfile
            cls.scratch=tempfile.TemporaryDirectory()
            cls.addClassCleanup(cls.scratch.cleanup)
            h.out=h.Path(cls.scratch.name)/'test'
            h.register()
            h.prepare(h.f.k.prepare())
            h.reconcile()
        cls.rows=h.replay(h.R)[0]
        cls.a=h.p.pool[0]
    def test_reconciliation(self):
        x=h.read('baseline_reconciliation')
        self.assertTrue(len(x)==48 and x.net_diff.abs().max()<.01 and x.dd_diff.abs().max()<.01)
    def test_arms(self):
        t=h.read('fill_reconciliation')
        self.assertTrue(t.reconstructed_arm.fillna('-').equals(t.observed_arm.fillna('-')))
    def test_execution(self):
        self.assertTrue(any(z['reason']=='lock' and z['sell']<z['stop'] for z in self.rows))
    def test_levels(self):
        z={'buy':100,'be':101}
        self.assertEqual([h.floor_at(self.a,z,dict(system='A'),0,x) for x in [114,115,125,140,160,200]],[0,101,105,115,130,150])
    def test_D(self):self.assertTrue(h.f.confirms(100,[140]+[120]*5,[130]+[120]*5))
    def test_equal_resets(self):self.assertFalse(h.f.confirms(100,[140,140]+[120]*4,[130]+[120]*5))
    def test_high_tracking(self):
        self.assertTrue(h.f.confirms(100,[140,150]+[145]*5,[140,150]+[144]*5))
    def test_monotonic(self):
        for c in h.steps:
            y=[h.floor_at(self.a,dict(buy=100,be=101),dict(system=c),0,x) for x in range(100,210)]
            self.assertEqual(y,sorted(y))
    def test_entry_delay(self):
        self.assertTrue(all(z['entry']==z['signal']+h.M for z in h.replay(h.R,1)[0]))
    def test_exit_delay(self):
        self.assertTrue(all(z['exit']==min(z['decision']+h.M,z['signal'].replace(hour=15,minute=20)) for z in h.replay(h.R,0,1)[0]))
    def test_pending(self):
        x=h.replay(h.R,3,3)[0]
        self.assertEqual(len(x),len(set(z['key'] for z in x)))
        self.assertTrue(all(z['exit'].strftime('%H:%M')<='15:20' for z in x))
    def test_missing(self):
        with self.assertRaises(ValueError):h.price(float('nan'),0,True,.05)
    def quote(self,age=0,qty=1,ask=100.05):
        t=datetime(2027,1,1,10,tzinfo=timezone(timedelta(hours=5,minutes=30)))
        return logger.observe('buy',qty,t,t,t,t+timedelta(seconds=age),[(100,10)],[(ask,10)],100,100)
    def test_stale(self):self.assertEqual(self.quote(age=4)['rejected'],'stale')
    def test_depth(self):self.assertEqual(self.quote(qty=11)['rejected'],'depth')
    def test_spread(self):self.assertEqual(self.quote(ask=105)['rejected'],'spread')
    def test_paper(self):
        book=logger.Paper(':memory:')
        book.record('a','1','s',self.quote(),1)
        book.record('b','1','s',self.quote(),1)
        with self.assertRaises(sqlite3.IntegrityError):book.record('a','1','s',self.quote(),1)
        self.assertEqual(book.db.execute('select count(*) from position').fetchone()[0],2)
        book.db.close()
    def artificial(self,ambiguous=False):
        a=copy.deepcopy(self.a)
        a.open[:3]=[100,120,89];a.low[:3]=[90,107,88];a.high[:3]=[121,122,90]
        return h.order(a,h.R,0,0,0,0,False,'',ambiguous)
    def test_ambiguity(self):self.assertEqual((self.artificial()['j'],self.artificial(True)['j']),(2,1))
    def test_gap(self):self.assertEqual(self.artificial()['raw'],89)
    def test_reentry(self):
        for a in self.rows:
            self.assertFalse(any(b['index']==a['index'] and a['entry']<b['signal']<=a['exit'] for b in self.rows))
    def test_simultaneous(self):self.assertEqual(self.rows[0]['index'],'NIFTY');self.assertEqual(self.rows[0]['entry'],self.rows[1]['entry'])
    def test_expiry(self):self.assertFalse(any(z['dte']==0 and z['index']=='SENSEX' for z in self.rows))
    def test_daily_cap(self):
        x=h.replay(h.R|h.C)[0]
        self.assertEqual(len(x),len(set(z['day'] for z in x)))
        self.assertTrue(all(z['lots']==2 for z in x))
    def test_two_lots(self):self.assertTrue(all(z['lots']==1 for z in h.replay(h.R|dict(lots=1))[0]))
    def test_single(self):
        x=h.replay(h.R|dict(single=True))[0]
        self.assertTrue(all(a['exit']<=b['entry'] for a,b in zip(x,x[1:])))
    def test_cash(self):self.assertFalse(h.replay({},cash=1)[0])
    def test_limit(self):
        rows,events,_=h.replay(h.R|dict(limit=5000))
        self.assertTrue(any(e['overshoot']>0 for e in events))
        self.assertTrue(all(z['entry']<e['time'] for z in rows for e in events if z['day']==e['day']))
    def test_cost(self):self.assertTrue(all(z['entryfee']>0 and z['exitfee']>0 and z['raw']>z['sell'] for z in self.rows))
    def test_round(self):self.assertEqual(h.price(100,.0011,True,.05),100.15)
    def test_causal(self):
        a=copy.deepcopy(self.a)
        b=h.order(a,h.R,0,0,0,0,False,'',False)
        a.high[b['j']:]=1e7
        self.assertEqual(h.order(a,h.R,0,0,0,0,False,'',False)['j'],b['j'])
    def test_integrity(self):
        new=h.g.hashes()
        old=json.loads((h.out/'research_configuration.json').read_text())['original_hashes']
        self.assertTrue(all(new[k]==v for k,v in old.items() if not k.endswith('kingmaker_phase6_5_execution_research.py')))
