"""Small independent oracles, threshold tests and negative controls."""
from itertools import product, permutations, combinations
from collections import Counter

from forms import Page, make, RU
from methods import METHODS, run, solve, lines, weights, Cell, columns
from metrics import connections, reference_rotate, score, CLASSES


def brute_force(matrix,ordered):
    rows,cols=len(matrix),len(matrix[0])
    scored=[(0,())]
    for k in range(1,min(rows,cols)+1):
        for left in combinations(range(rows),k):
            for right in permutations(range(cols),k):
                if ordered and tuple(sorted(right))!=right:
                    continue
                path=tuple(zip(left,right))
                vals=[matrix[i][j] for i,j in path]
                if all(vals):
                    scored.append((sum(vals),path))
    best=max(w for w,_ in scored)
    return best,sorted(path for w,path in scored if w==best)


def controls():
    checked=ties=0
    for n,m in product(range(1,4),repeat=2):
        for flat in product((0,1),repeat=n*m):
            mat=tuple(flat[i*m:(i+1)*m] for i in range(n))
            for ordered in (True,False):
                val,options=brute_force(mat,ordered)
                result,path=solve(mat,ordered)
                assert val==result and path in options and path==options[0]
                checked+=1
                ties+=len(options)>1
    assert solve(((9,7),(8,0)))==(15,((0,1),(1,0)))
    assert solve(((9,7),(8,0)),True)==(9,((0,0),))
    for d,ok in [(29,True),(30,True),(31,False)]:
        for sign in (-1,1):
            for gap,vertical in [(1,False),(2,True),(100,True),(101,False)]:
                a=Cell((100,0,140,20),'Город')
                b=Cell((100+d*sign,20+gap,140+d*sign,40+gap),'Лумир')
                assert bool(weights([a],[b],20,1.5,0)[0][0])==(ok and vertical)
    for gap in (49,50,51):
        assert len(lines('A B',[(0,0,8,20),None,(8+gap,0,16+gap,20)])[1][0])==1+(gap>50)

    def form(coords):
        return Page('unit','unit',(750,300),[(s,(x,y,x+8*len(s),y+20)) for s,x,y in coords],[],[],[])
    def predict(page,method):
        return run(method,*page.observation(),page.size,page.prior)
    def clean(start):
        return [('Город',0,start),('Банк',200,start),('Лумир',0,start+40),('Зетфонд',200,start+40)]
    single=[('Город',0,160),('Лумир',0,200)]
    for method in METHODS:
        for coords in ([],single,clean(0)[:2]):
            assert not predict(form(coords),method)['answers']
    solo={method:len(predict(form(clean(0)+single),method)['pairs']) for method in METHODS}
    assert solo['46a']==3 and solo['mono']==2
    for x in (21,19):
        trial=form(clean(0)[:2]+[('Лумир',20,40),('Зетфонд',200,40),('Мелия',x,70)]+clean(160))
        out=predict(trial,'defer')
        assert out['trace']==dict(delayed=1,confirmed=int(x==21),removed=int(x==19)),out
        assert len(out['pairs'])==3+(x==21)
        assert [v[0] for _,l,v in out['pairs'] if l[:2]==(0,0)]==([20] if x==21 else [])
    for gap in (199,200,201):
        trial=form([('Город',0,0),('Банк',gap,0),('Должность',400,0),
                    ('Лумир',95,40),('Снежник',400,40)]+clean(160))
        out=predict(trial,'defer')
        assert out['trace']['removed']==(gap<=200) and len(out['pairs'])==3+(gap==201)
    trial=make('unit',0,'clean',3,2,20,10,RU[:3])
    base=predict(trial,'46a')
    pairs=base['pairs']
    assert len(pairs)==6
    wrong=[(pairs[0][0],pairs[3][1],pairs[0][2])]+pairs[1:]
    for variant,expected in [(wrong,(5,1,1)),(pairs[1:],(5,0,1)),(pairs+pairs[:1],(6,1,0))]:
        assert tuple(c.total() for c in connections(trial,variant))==expected
    assert columns.adjust([],wrong,CLASSES,*trial.size)==base['answers']
    for k in (69,70,71):
        old=[dict(type='УЛИЦА',category=CLASSES['УЛИЦА'],bbox=[100-k,40,200-k,60],confidence=.95)]
        ans=columns.adjust(old,[('ГОРОД',(0,0,40,20),(0,40,100,60))],CLASSES,300,100)
        assert (ans[0]['type']=='ГОРОД')==(k>70)
    for size in (49,50,51):
        assert bool(score.match_pairs([(0,0,size,20)],[(0,0,100,20)],score.iou_box))==(size>=50)
    return dict(matrices=checked,ties=ties,single_after_full=solo,mutations=3,margin=[9,10,11],
                weak_confirmation=[21,19],dx=[29,30,31],gap=[1,2,100,101],conflict=[69,70,71])


def angles(page,out):
    tests=0
    for method in METHODS:
        for angle in (0,90,180,270):
            rotated=run(method,*page.observation(),page.size,page.prior,angle)
            expected=sorted((k,reference_rotate(l,page.size,angle),reference_rotate(v,page.size,angle))
                            for k,l,v in out[method]['pairs'])
            assert sorted(rotated['pairs'])==expected
            assert sorted((e['type'],tuple(e['bbox'])) for e in rotated['answers'])==sorted(
                (e['type'],reference_rotate(e['bbox'],page.size,angle)) for e in out[method]['answers'])
            tests+=1
    return tests
