"""Independent audit of frozen synthetic coordinate fixtures and ownership proposals."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
import json
from copy import deepcopy
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
ROOT = LAB.parents[1]
LUNA = HERE.parent / 'luna'
sys.path[:0] = [str(LUNA), str(LAB / 'review-layout-sol'), str(LAB)]
import ownership as subject
import audit_layout as prior

def canon(value):
    return json.loads(json.dumps(value, ensure_ascii=False))

def freeze(value):
    return tuple(map(freeze, value)) if isinstance(value, list) else value

def box(word, x, y):
    return (x, y, x + 8 * len(word), y + 20)

def observation(words):
    text = []
    cells = []
    for word, (x, y, r, b) in sorted(words, key=lambda a:(a[1][1],a[1][0],a[0])):
        if text:
            text.append('\n')
            cells.append(None)
        text.append(word)
        for i, ch in enumerate(word):
            cells.append(None if ch == ' ' else (x+(r-x)*i//len(word), y,
                         x+(r-x)*(i+1)//len(word), b))
    return ''.join(text), cells

def subtract(a,b):
    remaining = list(b)
    excess = []
    matched = []
    for x in a:
        if x in remaining:
            remaining.remove(x)
            matched.append(x)
        else:
            excess.append(x)
    return excess, matched

def stat(gold, base, pred, empty):
    fp, tp = subtract(pred, gold)
    bf, bt = subtract(base, gold)
    return {'tp':len(tp), 'fp':len(fp), 'fn':len(gold)-len(tp),
            'new_fp':len(subtract(fp,bf)[0]), 'removed_fp':len(subtract(bf,fp)[0]),
            'gain_tp':len(subtract(tp,bt)[0]), 'lost_tp':len(subtract(bt,tp)[0]),
            'empty_fp':sum(p[1] in empty for p in fp)}

def fixture(items, labels, empty=()):
    words = [(s,box(s,x,y)) for s,x,y in items]
    gold = []
    for kind, label, values in labels:
        fragments = [words[i][1] for i in values]
        span = tuple(fn(f[i] for f in fragments) for i,fn in enumerate((min,min,max,max)))
        gold.append((kind,words[label][1],span))
    return words, gold, [words[i][1] for i in empty]

def expected_grids(inline):
    for dy, dx, wrap in product((21,22,23,30,35,36,37),(-11,-10,-9,0,9,10,11),(True,False)):
        x,y = (300,50) if inline else (40,105)
        items = [('City',40,50),('Orbella',x,y),('Vela',x+dx,y+dy),
                 ('Bank',620,50),('Faycredit',x+580,y)]
        yield fixture(items,[('ГОРОД',0,[1,2] if wrap else [1]),('БАНК',3,[4])])

def geometry_conflict(a,b):
    for x in a[1:]:
        for y in b[1:]:
            if set(range(x[0],x[2])) & set(range(y[0],y[2])) and set(range(x[1],x[3])) & set(range(y[1],y[3])):
                return True
    return False

def solve(words,gold,empty):
    text,cells = observation(words)
    base = subject.columns.parts(text,cells)
    local = subject.local(text,cells)
    joined = subject.joined(text,cells)
    shared = sorted(set(local).intersection(joined))
    eligible = [a for a in shared if a not in base and not any(geometry_conflict(a,b) for b in base)
                and not geometry_conflict(('x',a[1],a[1]),('x',a[2],a[2]))]
    additions = [a for a in eligible if sum(geometry_conflict(a,b) for b in eligible)==1]
    expected = {'46a':base, 'local':local, 'joined':joined, 'intersection':shared, 'base_shared':base+additions}
    rejected = sorted(set(shared)-set(base)-set(additions))
    actual,blocked = subject.decide(text,cells)
    assert actual == expected and blocked == rejected
    digest = sha256(json.dumps([text,cells],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    stats = {method:stat(gold,base,output,empty) for method,output in actual.items()}
    return {'words':words,'gold':gold,'empty':empty,'input_sha256':digest,
            'outputs':actual,'stats':stats,'blocked':blocked,
            'base_disputed':[p for p in base if p not in shared],
            'base_disputed_fp':len(subtract([p for p in base if p not in shared],gold)[0])}

def compare(row, ref):
    for key in ('gold','empty','outputs','stats','blocked','base_disputed','base_disputed_fp','input_sha256'):
        assert canon(ref[key]) == row[key], (row['key'],key)

def audit():
    assert Path(subject.columns.__file__).resolve()==ROOT/'scripts/ner/cpu90_candidate/columns.py'
    stored=json.loads((LUNA/'results.json').read_text())
    old=json.loads((LAB/'review-layout-sol/audit-results.json').read_text())
    expected_layout=[]
    rotation_checks=0
    for family,case in product(prior.FAMILIES,prior.SCENARIOS):
        words,gold,empty=prior.expected_fixture(family,case)
        # Word order in the old independent fixture represented as a Counter.
        words=list(words.elements())
        for angle in prior.ANGLES:
            text,cells=observation(words)
            rotated=[prior.pixel_turn(c,angle,1200,900) for c in cells]
            assert [prior.subject.restore(c,angle,1200,900) for c in rotated]==cells
            rotation_checks += sum(c is not None for c in cells)
        expected_layout.append((family+'/'+case,words,[(k,l,v) for _,k,l,v,_ in gold],empty))
    mixed=[
        fixture([('City',40,50),('Orbella',40,105),('Vela',40,135),('Bank',620,50),
                 ('Faycredit',620,105),('Vela',620,135)],[('ГОРОД',0,[1,2]),('БАНК',3,[4])]),
        fixture([('City',40,50),('Bank',620,50),('not provided',620,105),('Occupation',40,310),
                 ('Mistseer',40,365)],[('ДОЛЖНОСТЬ',3,[4])],[0,1])]
    groups={'layout':[(w,g,e) for _,w,g,e in expected_layout],
            'sol':[(freeze(p['words']) ,freeze(p['truth']),freeze(p['empty'])) for p in old['negative_probes']],
            'grid':list(expected_grids(False)),'inline_grid':list(expected_grids(True)),'mixed':mixed}
    totals={}
    ledger={}
    families=defaultdict(lambda:defaultdict(Counter))
    for group,fixtures in groups.items():
        rows=stored['pages'][group]
        assert len(rows)==len(fixtures)
        summary=defaultdict(Counter)
        ledger[group]=[]
        for row,(words,gold,empty) in zip(rows,fixtures):
            # Stored word order is irrelevant, but exact multiplicities and rectangles must match.
            assert Counter(freeze(row['words']))==Counter(words)
            assert Counter(freeze(row['gold']))==Counter(gold)
            assert Counter(freeze(row['empty']))==Counter(empty)
            ref=solve(words,list(gold),list(empty))
            compare(row,ref)
            if group=='sol':
                previous=old['negative_probes'][int(row['key'])]
                assert all(row['outputs'][method]==previous['predictions'][method]
                           for method in ('46a','local','joined'))
            for name,m in ref['stats'].items():
                summary[name].update(m)
                if group=='layout':
                    families[row['key'].split('/')[0]][name].update(m)
            ledger[group].append({'key':row['key'],'input':ref['input_sha256'],
                 'stats':ref['stats'],'new_base_shared_fp':subtract(subtract(ref['outputs']['base_shared'],list(gold))[0],
                     subtract(ref['outputs']['46a'],list(gold))[0])[0]})
        assert canon(summary)==stored['totals'][group]
        totals[group]=summary
    # Hidden owner pairs: same observable input, one disjoint city answer, one shared neighbor.
    for group in ('grid','inline_grid'):
        r=stored['pages'][group]
        assert len({p['input_sha256'] for p in r})==49
        for a,b in zip(r[::2],r[1::2]):
            assert a['input_sha256']==b['input_sha256'] and a['outputs']==b['outputs']
            assert a['gold'][0]!=b['gold'][0] and a['gold'][1]==b['gold'][1]
    inline_errors=[]
    for i,r in enumerate(ledger['inline_grid']):
        if r['new_base_shared_fp']:
            assert i%2==0 and len(r['new_base_shared_fp'])==1
            dy=(21,22,23,30,35,36,37)[i//14]
            dx=(-11,-10,-9,0,9,10,11)[(i//2)%7]
            assert r['new_base_shared_fp'][0]==('ГОРОД',(40,50,72,70),(300,50,356,70))
            inline_errors.append((dy,dx))
    assert len(inline_errors)==24
    layout=stored['pages']['layout']
    assert len({r['input_sha256'] for r in layout})==24
    ambiguous=[]
    for family in prior.FAMILIES:
        a,b=[r for r in layout if r['key'] in (family+'/wrap',family+'/orphan')]
        assert a['input_sha256']==b['input_sha256']
        assert not set(freeze(a['gold']))&set(freeze(b['gold']))
        ambiguous.extend([a,b])
    all_gold=sum(len(r['gold']) for r in layout)
    pair_gold=sum(len(r['gold']) for r in ambiguous)
    inherited_tp=sum(r['stats']['46a']['tp'] for r in ambiguous)
    assert (all_gold,pair_gold,inherited_tp)==(144,36,10)
    bounds={'max_tp':all_gold-pair_gold//2,'max_tp_zero_fp':all_gold-pair_gold,
            'max_tp_no_new_fp_preserve_base':all_gold-pair_gold+inherited_tp}
    # Fresh observable tests with explicit hidden labels.
    fresh_specs={
        'inline_positive':fixture([('City',90,110),('Nivora',350,110),
                                 ('Bank',650,510),('Kelcredit',910,510)],
                                [('ГОРОД',0,[1]),('БАНК',2,[3])]),
        'vertical_positive':fixture([('City',100,70),('Bank',680,70),
                                   ('Nivora',100,125),('Kelcredit',680,125)],
                                  [('ГОРОД',0,[2]),('БАНК',1,[3])]),
        'fresh_empty_note':fixture([('City',100,70),('Nivora',100,125)],[],[0]),
        'fresh_refusal_with_neighbor':fixture([('Bank',100,70),('not provided',100,125),
                   ('City',680,450),('Nivora',680,505)],[('ГОРОД',2,[3])],[0]),
        'fresh_hidden_wrap':fixture([('City',100,70),('Nivora',360,70),('Vela',351,105)],
                                  [('ГОРОД',0,[1,2])]),
        'fresh_hidden_orphan':fixture([('City',100,70),('Nivora',360,70),('Vela',351,105)],
                                    [('ГОРОД',0,[1])]),
    }
    fresh={key:solve(*args) for key,args in fresh_specs.items()}
    assert fresh['fresh_hidden_wrap']['input_sha256']==fresh['fresh_hidden_orphan']['input_sha256']
    assert fresh['inline_positive']['stats']['base_shared']['tp']==2
    assert fresh['vertical_positive']['stats']['46a']['tp']==2
    assert fresh['fresh_empty_note']['stats']['base_shared']['new_fp']==1
    assert fresh['fresh_refusal_with_neighbor']['stats']['base_shared']['new_fp']==1
    # Direct combine controls distinguish multiplicity, touch and partial overlap across roles.
    a=('ГОРОД',(0,0,10,10),(30,0,40,10))
    b=('БАНК',(10,0,20,10),(40,0,50,10))
    c=('СТРАНА',(39,0,49,10),(70,0,80,10))
    d=('БАНК',a[1],a[2])
    e=('ДОЛЖНОСТЬ',(90,0,100,10),(110,0,120,10))
    checks=0
    for order in permutations([b,c,d,e,e]):
        out,blocked=subject.combine([a,a],order)
        assert out==[a,a,b,e] and blocked==sorted([c,d])
        checks+=1
    # FP replacement and duplicated TP/FP retain multiplicities.
    assert stat([a],[a,b],[a,a,e],[]) == {'tp':1,'fp':2,'fn':0,'new_fp':2,'removed_fp':1,'gain_tp':0,'lost_tp':0,'empty_fp':0}
    assert subject.measure(subject.page([], [('x',a[0],a[1],a[2],[a[2]])]),{'46a':[a,b],'x':[a,a,e]})['x']==stat([a],[a,b],[a,a,e],[])
    # Counterfactual mutations: execute the same comparator as the review.
    mutation_results={}
    r=stored['pages']['grid'][0]
    ref=solve(*groups['grid'][0])
    def check_mutation(name, mutate, original=r, expected=ref):
        altered=deepcopy(original)
        mutate(altered)
        try:
            compare(altered,expected)
        except AssertionError as error:
            mutation_results[name]={'detected':True,'field':error.args[0][1]}
        else:
            raise AssertionError(name)
    check_mutation('erase_base',lambda row:row['outputs'].__setitem__('46a', []))
    check_mutation('left_shift_ignored',lambda row:row['gold'][0][2].__setitem__(0,40))
    check_mutation('duplicate_truth',lambda row:row['gold'].append(row['gold'][0]))
    check_mutation('switch_owner',lambda row:row.__setitem__('gold',stored['pages']['grid'][1]['gold']))
    check_mutation('replace_fp_equal_count',
        lambda row:row['outputs']['base_shared'][0].__setitem__(0,'БАНК'))
    check_mutation('hide_new_fp',lambda row:row['stats']['base_shared'].__setitem__('new_fp',0),
                   stored['pages']['inline_grid'][0],solve(*groups['inline_grid'][0]))
    check_mutation('drop_base_link',lambda row:row['outputs']['base_shared'].pop())
    return {'totals':totals,'family_totals':families,'ledger':ledger,'bounds':bounds,
            'rotation_checks':rotation_checks,'inline_fp_offsets':inline_errors,'fresh':fresh,
            'permutations':checks,'unique_permutations':len(set(permutations([b,c,d,e,e]))),
            'mutations':mutation_results}

if __name__=='__main__':
    print(json.dumps(audit(),ensure_ascii=False,sort_keys=True,indent=2))
