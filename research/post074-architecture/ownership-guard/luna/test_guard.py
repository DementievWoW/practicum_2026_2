import unittest, inspect
from guard import causes, evaluate, FLAGS, decide, overlap
from run import observation, tup, frozen

class GuardTests(unittest.TestCase):
    def fixture(self, words, label, value):
        text, boxes=observation(words)
        p=('ГОРОД',words[label][1],words[value][1])
        return text,boxes,p
    def test_refusal_whole(self):
        for s,expected in [('not provided',True),('Not Provided',True),('Not Provided Bank',False)]:
            words=[('City',(40,50,72,70)),(s,(300,50,300+8*len(s),70))]
            t,b,p=self.fixture(words,0,1)
            self.assertEqual('R' in causes(t,b,p),expected)
    def test_tail_boundaries(self):
        for dx,dy,expected in [(55,30,True),(56,30,False),(0,20,False),(0,21,True),(0,40,True),(0,41,False)]:
            words=[('City',(40,50,72,70)),('Orbella',(300,50,356,70)),
                   ('Vela',(300+dx,50+dy,332+dx,70+dy))]
            t,b,p=self.fixture(words,0,1)
            self.assertEqual('T' in causes(t,b,p),expected,(dx,dy))
    def test_interface(self):
        self.assertEqual(list(inspect.signature(evaluate).parameters),['text','boxes'])
        self.assertEqual(list(inspect.signature(decide).parameters),['text','boxes'])
    def test_base_preserved(self):
        for rows in frozen()['pages'].values():
            for row in rows:
                t,b=observation(row['words'])
                old,new,_=evaluate(t,b)
                for out in new.values():
                    self.assertEqual(out[:len(old['46a'])],old['46a'])
    def test_negative_snapshot(self):
        import hashlib,json
        row=frozen()['pages']['grid'][0]
        def digest(words):
            return hashlib.sha256(json.dumps(observation(words),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        self.assertEqual(digest(row['words']),row['input_sha256'])
        words=[(s,tuple(b)) for s,b in row['words']]
        s,b=words[0]
        words[0]=(s+'x',b)
        self.assertNotEqual(digest(words),row['input_sha256'])
        words[0]=(s,(b[0]+1,b[1],b[2]+1,b[3]))
        self.assertNotEqual(digest(words),row['input_sha256'])
    def test_role_and_count_substitution(self):
        from ownership import Page, measure
        a=('ГОРОД',(0,0,10,10),(20,0,30,10))
        p=Page('','',(100,100),[],[('0',*a,[])],[],[])
        wrong=('БАНК',a[1],a[2])
        stats=measure(p,{'46a':[a],'role':[wrong],'count':[a,a]})
        self.assertEqual((stats['role']['lost_tp'],stats['role']['new_fp']),(1,1))
        self.assertEqual(stats['count']['new_fp'],1)
    def test_exact_transform_detects_one_pixel(self):
        from invariance import mapped, equal_answers
        p=('ГОРОД',(0,0,10,10),(20,0,30,10))
        q=mapped(p,2,17,31)
        k,l,v=q
        bad=(k,(l[0]+1,*l[1:]),v)
        self.assertTrue(equal_answers([q],[q]))
        self.assertFalse(equal_answers([q],[bad]))
    def test_touch(self):
        self.assertFalse(overlap((0,0,10,10),(10,0,20,10)))

if __name__=='__main__': unittest.main()
