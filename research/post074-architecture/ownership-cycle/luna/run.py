from pathlib import Path
from ownership import LAB, decide, measure, conflict, probes, grid, inline_grid, page, box, union
import json, hashlib
from collections import Counter
import layout_families as family
from source import restore

ROOT=LAB.parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    for line in (Path(__file__).parent/'inputs.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert sha(ROOT/n)==h,n
    manifest=LAB/'manifest.sha256'
    for line in manifest.read_text().splitlines():
        h,n=line.split('  ',1)
        assert sha(ROOT/n)==h,n
    return sha(manifest)

def main():
    before=verify()
    groups={}
    totals={}
    examples={}
    def record(group,key,p,obs=None):
        text,boxes=obs or p.observation()
        outputs,blocked=decide(text,boxes)
        stats=measure(p,outputs)
        total=totals.setdefault(group,{})
        for method,s in stats.items():
            total.setdefault(method,Counter()).update(s)
        gold=Counter((k,l,v) for _,k,l,v,_ in p.gold)
        base=Counter(outputs['46a'])
        disputed=[x for x in outputs['46a'] if x not in outputs['local'] or x not in outputs['joined']]
        wrong=sum((Counter(disputed)-gold).values())
        row={'key':key,'words':p.words,'empty':p.empty,'input_sha256':hashlib.sha256(json.dumps([text,boxes],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
             'gold':list(gold.elements()),'outputs':outputs,'stats':stats,
             'base_disputed':disputed,'base_disputed_fp':wrong,'blocked':blocked}
        groups.setdefault(group,[]).append(row)
        for method,s in stats.items():
            for kind in ('new_fp','lost_tp','empty_fp'):
                if s[kind]:
                    examples.setdefault(group+'/'+method+'/'+kind,key)
        assert outputs['base_shared'][:len(outputs['46a'])]==outputs['46a']
        additions=outputs['base_shared'][len(outputs['46a']):]
        assert all(not conflict(a,b) for i,a in enumerate(additions)
                   for b in outputs['46a']+additions[:i])
        return row
    for f in ('stacked','inline','mixed'):
        for c in family.CASES:
            p=family.generate(f,c,0)
            record('layout',f+'/'+c,p)
            for angle in (0,90,180,270):
                t,b=p.observation()
                rot=[family.turn(x,angle,*p.size) for x in b]
                assert [restore(x,angle,*p.size) for x in rot]==b
    for i,p in enumerate(probes()):
        record('sol',str(i),p)
    for i,p in enumerate(grid()):
        record('grid',str(i),p)

    for i,p in enumerate(inline_grid()):
        record('inline_grid',str(i),p)
    # Две независимые колонки с разной принадлежностью хвоста.
    ws=[(s,box(s,x,y)) for s,x,y in [('City',40,50),('Orbella',40,105),('Vela',40,135),
        ('Bank',620,50),('Faycredit',620,105),('Vela',620,135)]]
    l,v,t,l2,v2,t2=[b for _,b in ws]
    record('mixed','wrap-orphan',page(ws,[('a','ГОРОД',l,union([v,t]),[v,t]),('b','БАНК',l2,v2,[v2])]))
    ws=[(s,box(s,x,y)) for s,x,y in [('City',40,50),('Bank',620,50),
        ('not provided',620,105),('Occupation',40,310),('Mistseer',40,365)]]
    l,l2,ref,l3,v3=[b for _,b in ws]
    record('mixed','empty-refusal-filled',page(ws,[('c','ДОЛЖНОСТЬ',l3,v3,[v3])],[l,l2]))
    assert verify()==before
    return {'baseline_manifest':before,'baseline_columns':sha(ROOT/'scripts/ner/cpu90_candidate/columns.py'),
            'totals':totals,'examples':examples,'pages':groups}
if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
