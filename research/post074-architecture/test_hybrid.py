"""Small invariant checks for the calibrated binding experiment."""
import unittest
from hybrid import pages, combine, m
from metrics import connections, count

class HybridTests(unittest.TestCase):
    def test_baseline_preserved(self):
        for p in pages(4199,'check'):
            base=m.propose('46a',*p.observation())[0]
            self.assertEqual(combine(p,None,None),base)
            for t in (0.,1.,2.5):
                out=combine(p,[.62257496,-.70816658,-1.31236825,.01910005,
                               .63374263,1.04754037,.23002422,.11263818],t)
                self.assertEqual(out[:len(base)],base)
                bt,_,_=connections(p,base)
                tp,_,_=connections(p,out)
                self.assertEqual(count(bt-tp),0)
                self.assertEqual(len({l for k,l,v in out}),len(out))
                self.assertEqual(len({v for k,l,v in out}),len(out))

if __name__=='__main__': unittest.main()
