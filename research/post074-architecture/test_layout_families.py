import unittest
from layout_families import generate, normalized, local, joined
from metrics import connections, count

class LayoutTests(unittest.TestCase):
    def test_roundtrip(self):
        for family in ('stacked','inline','mixed'):
            for angle in (0,90,180,270):
                p=generate(family,'clean',angle)
                self.assertEqual(normalized(p,angle),p.observation())

    def test_indistinguishable_continuation(self):
        for family in ('stacked','inline','mixed'):
            a=generate(family,'wrap',0)
            b=generate(family,'orphan',0)
            self.assertEqual(a.observation(),b.observation())
            self.assertNotEqual(a.gold,b.gold)
            out=joined(*a.observation())
            self.assertGreater(count(connections(a,out)[0]),0)
            self.assertGreater(count(connections(b,out)[1]),0)

if __name__=='__main__':unittest.main()
