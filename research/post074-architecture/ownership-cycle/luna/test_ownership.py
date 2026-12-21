import unittest
from ownership import overlap, combine, probes, measure, grid, decide
class OwnershipTest(unittest.TestCase):
    def test_touch(self):
        self.assertFalse(overlap((0,0,10,10),(10,0,20,10)))
        self.assertTrue(overlap((0,0,10,10),(9,0,20,10)))
    def test_competing_roles(self):
        a=('ГОРОД',(0,0,10,10),(30,0,40,10))
        b=('БАНК',(15,0,25,10),(39,0,50,10))
        self.assertEqual(combine([a],[b])[0],[a])
        self.assertEqual(combine([],[a,b])[0],[])
        self.assertEqual(combine([],[b,a]),combine([],[a,b]))
    def test_repeat(self):
        a=('ГОРОД',(0,0,10,10),(30,0,40,10))
        self.assertEqual(combine([a],[a])[0],[a])
        self.assertEqual(combine([],[a,a])[0],[a])
    def test_order(self):
        from itertools import permutations
        a=('ГОРОД',(0,0,10,10),(30,0,40,10))
        b=('БАНК',(15,0,25,10),(39,0,50,10))
        c=('СТРАНА',(60,0,70,10),(80,0,90,10))
        for order in permutations([a,b,c,a]):
            self.assertEqual(combine([],order),([c],sorted([a,b])))
    def test_multiset(self):
        p=next(probes())
        a=('ГОРОД',(0,0,10,10),(30,0,40,10))
        s=measure(p,{'46a':[a],'x':[a,a]})
        self.assertEqual(s['x']['new_fp'],1)

class GridTest(unittest.TestCase):
    def test_grid(self):
        pages=list(grid())
        self.assertEqual(len(pages),98)
        for a,b in zip(pages[::2],pages[1::2]):
            self.assertEqual(a.observation(),b.observation())
            self.assertNotEqual(a.gold,b.gold)
            _,_,_,v,parts=a.gold[0]
            self.assertEqual(v,(min(x[0] for x in parts),min(x[1] for x in parts),
                                max(x[2] for x in parts),max(x[3] for x in parts)))
    def test_permutation(self):
        from itertools import permutations
        a=('ГОРОД',(0,0,10,10),(30,0,40,10))
        b=('БАНК',(15,0,25,10),(39,0,50,10))
        c=('СТРАНА',(60,0,70,10),(80,0,90,10))
        for order in permutations([a,b,c]):
            out,blocked=combine([],order)
            self.assertEqual(out,[c])
            self.assertEqual(blocked,sorted([a,b]))
    def test_inference_interface(self):
        import inspect
        self.assertEqual(list(inspect.signature(decide).parameters),['text','boxes'])

if __name__=='__main__':
    unittest.main()
