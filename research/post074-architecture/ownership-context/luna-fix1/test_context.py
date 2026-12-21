"""Адресные наблюдаемые пробы. Запуск python -B test_context.py."""
import unittest
from run import generate, helper, solve, digest
from context import overlap

def run(words):
    return solve(*helper.observation(words))
def maintrace(words):
    return next(t for t in run(words)[1] if t[0][1][0]==40)
def votes(words):
    return maintrace(words)[2]

class Tests(unittest.TestCase):
    def fixture(self,ctx):
        return generate(1,0,30,ctx)[0]
    def test_401_swap_rows(self):
        w=self.fixture(5)
        z=[(s,(x,{300:420,420:300}.get(y,y),r,{300:420,420:300}.get(y,y)+20))
           for s,(x,y,r,b) in w]
        self.assertEqual(sorted(map(len,votes(w))),sorted(map(len,votes(z))))
        def main(out):
            return {k:[p for p in v if p[1][0]==40 and p[1][1]==105] for k,v in out.items() if k!='review'}
        self.assertEqual(main(run(w)[0]),main(run(z)[0]))
    def test_402_duplicate(self):
        w=self.fixture(1)
        self.assertEqual(len(votes(w)[0]),1)
        # Exact duplicate observations must not create another physical row.
        z=w+[w[-1]]
        traces=run(z)[1]
        self.assertTrue(all(len(v)<=1 for s,t,vs in traces for v in vs))
    def test_403_foreign_label(self):
        w=self.fixture(1)
        s,b=w[-2];w[-2]=('Bank',b)
        self.assertEqual(sum(map(len,votes(w))),0)
    def test_404_prefix(self):
        w=self.fixture(1);s,b=w[-1];w[-1]=(s+'x',(b[0],b[1],b[2]+8,b[3]))
        self.assertEqual(sum(map(len,votes(w))),0)
    def test_405_label_tail(self):
        w=self.fixture(0);s,b=w[2];w[2]=('Bank',b)
        self.assertFalse(any(s[1][0]==40 for s,t,v in run(w)[1]))
    def test_406_competition(self):
        w=generate(1,0,21,0)[0];w.append(('Noren',(300,145,340,165)))
        self.assertFalse(any(s[1][0]==40 for s,t,v in run(w)[1]))
    def test_407_bounds(self):
        for dy,expected in [(20,False),(21,True),(40,True),(41,False)]:
            w=self.fixture(0);s,b=w[2];w[2]=(s,(b[0],105+dy,b[2],125+dy))
            self.assertEqual(any(s[1][0]==40 for s,t,v in run(w)[1]),expected,dy)
        for dx,expected in [(55,True),(56,False),(57,False)]:
            w=self.fixture(0);s,b=w[2];w[2]=(s,(300+dx,b[1],340+dx,b[3]))
            self.assertEqual(any(s[1][0]==40 for s,t,v in run(w)[1]),expected,dx)
    def test_408_transform_overlap(self):
        w=self.fixture(1)
        out,_=run(w)
        def transform(box):
            x,y,r,b=box
            return (2*x+17,2*y+31,2*r+17,2*b+31)
        z=[(s,transform(b)) for s,b in w]
        actual,_=run(z)
        def pred(p):return (p[0],transform(p[1]),transform(p[2]))
        for name,answers in out.items():
            expected=[tuple(pred(p) for p in pair) for pair in answers] if name=='review' else [pred(p) for p in answers]
            self.assertEqual(actual[name],expected,name)
        self.assertFalse(overlap((10,20,30,40),(30,20,50,40)))
        self.assertTrue(overlap((10,20,30,40),(29,20,50,40)))
    def test_409_gold_isolation(self):
        from collections import Counter
        w,g,_,_=generate(0,0,21,0)
        self.assertNotEqual(g[0][0],g[1][0])
        self.assertEqual(run(w),run(w))
        self.assertNotEqual(digest(g[0]),digest(g[1]))
        gold=g[1]
        k,l,v=gold[0]
        mutations=[gold[1:],[(k,l,g[0][0][2]),*gold[1:]],
                   [('БАНК',l,v),*gold[1:]],
                   [(k,l,(v[0]+1,*v[1:])),*gold[1:]],gold+[gold[0]]]
        def compare(a,b):return Counter(a)==Counter(b)
        for bad in mutations:self.assertFalse(compare(gold,bad))
        self.assertTrue(compare(gold,list(reversed(gold))))
    def test_conflict_21(self):
        w=self.fixture(5)
        w.append(('City',(40,540,72,560)))
        w.append(('Orbella',(300,540,356,560)))
        out,_=run(w)
        self.assertFalse(any(p[1][0]==40 for p in out['two'][len(out['full']):]))

if __name__=='__main__':unittest.main()
