"""Адресные пробы границы Sol. python -B test_fix.py."""
import unittest
from run import helper, solve

def words(items):
    return [(s,(x,y,x+8*len(s),y+20)) for s,x,y in items]

CORE=[('City',81,91),('Vironia',341,91),('Teral',339,130),
      ('Bank',700,91),('Novafund',960,91)]
REPEAT=[('City',81,331),('Vironia Teral',341,331)]

def repeats(n):
    return REPEAT[:2] * int(n>0) + ([('City',81,451),('Vironia Teral',341,451)] if n==2 else [])

def own(items):
    w=words(items)
    out,trace=solve(*helper.observation(w))
    l=w[0][1]
    return ([p for p in out['one'] if p[1]==l],
            [p for p in out['two'] if p[1]==l],
            [p for p in out['review'] if p[0][1]==l],
            [p for p in trace if p[0][1]==l])

class Tests(unittest.TestCase):
    def test_positive(self):
        for n in (0,1,2):
            w=CORE+repeats(n)
            one,two,review,trace=own(w)
            self.assertEqual(len(review),1)
            self.assertEqual([len(x) for x in trace[0][2]],[0,n])
            self.assertEqual(len(one),int(n>=1))
            self.assertEqual(len(two),int(n>=2))
    def test_next_label(self):
        for n in (0,1,2):
            for x in (81,92,341):
                self.assertEqual(own(CORE+[('City',x,112)]+repeats(n)),([],[],[],[]))
    def test_other_column(self):
        for y in (112,130):
            self.assertEqual(len(own(CORE+[('City',700,y)]+REPEAT)[2]),1)
    def test_boundaries(self):
        for y,allowed in ((91,True),(111,False),(130,False),(151,True)):
            # Labels at or before the tail stop continuation in this column.
            # At y=91 the duplicate label occupies the first label, so probe elsewhere.
            if y==91:continue
            self.assertEqual(bool(own(CORE+[('City',81,y)]+REPEAT)[2]),allowed,y)
    def test_tail_bounds(self):
        for dy in (20,21,40,41):
            core=CORE[:2]+[('Teral',339,91+dy)]+CORE[3:]
            self.assertEqual(bool(own(core+REPEAT)[2]),20<dy<=40,dy)

if __name__=='__main__':unittest.main()
