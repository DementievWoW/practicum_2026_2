"""Sol independent oracle: fixed slot geometry, mutation checks and metric replay."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB))
import methods

ROLES = (
    ('ГОРОД', 'Город', 'Лумир'), ('БАНК', 'Банк', 'Зетфонд'),
    ('ДОЛЖНОСТЬ', 'Должность', 'Снежник'), ('СТРАНА', 'Гражданство', 'Мелия'),
)
FACTORS = ('missing','shift','rotation','wrap','overlap','duplicate','swap','noise','sections','columns')
PAIR = ('missing','shift','wrap','noise','rotation','overlap')
LEVELS = dict(shift=(-31,-30,29,30,31), rotation=(90,180,270,90,270),
              overlap=(1,2,4,8,12), columns=(1,2,5,6,7))
def freeze(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',',':'))

def turn(b, size, angle):
    x,y,r,t=b
    w,h=size
    return {0:(x,y,r,t),90:(h-t,x,h-y,r),180:(w-r,h-t,w-x,h-y),
            270:(y,w-r,t,w-x)}[angle%360]

def unturn(b, size, angle):
    return turn(b, size[::-1] if angle%180 else size, -angle)

def area(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def rect(x,y,width=64):
    return (x,y,x+width,y+20)

def span(fr):
    return (min(r[0] for r in fr),min(r[1] for r in fr),max(r[2] for r in fr),max(r[3] for r in fr))

def straight(p):
    return Counter((s,unturn(b,p['size'],p['angle'])) for s,b in p['physical'])

def raw(p):
    return freeze(sorted(p['physical']))

def registry(n, rows, effects=(), paired=False, index=0, angle=0):
    # Independent reference, dimensions and slot roles first, then physical changes.
    slots={}
    for row in range(rows):
        for col in range(n):
            x=120+220*col; y=40+160*row
            slots[row,col]=[ROLES[(row+col)%4],rect(x,y),[rect(x,y+36)]]
    level=LEVELS.get(effects[0],(1,2,3,4,5))[index] if effects and not paired else None
    other=[]
    for f in effects:
        if f=='missing':
            targets=[(0,3)] if paired else [(0,col) for col in (range(3) if index==4 else [index])]
            for s in targets: slots[s][2]=[]
        if f=='shift':
            k,l,fr=slots[0,0]
            x,y,r,t=fr[0]; d=31 if paired else level
            slots[0,0][2]=[(x+d,y,r+d,t)]
        if f=='wrap':
            targets=[(0,1)] if paired else ([(0,0),(1,1)] if index==4 else [(0,index)])
            for s in targets:
                x,y,_,_=slots[s][2][0]
                slots[s][2].append(rect(x,y+22,32))
        if f=='overlap':
            x,y,r,t=slots[0,1 if paired else 0][2][0]
            d=4 if paired else level
            other.append(('Заметка',rect(r-d,y)))
        if f=='duplicate':
            for col in ((0,1) if index==4 else (index,)):
                role,l,fr=slots[0,col]
                x,y,r,t=fr[0]; other.append((role[2],rect(x,y+76)))
        if f=='noise':
            targets=[(1,2)] if paired else ([(0,0),(1,0)] if index==4 else [(0,index)])
            for s in targets:
                l=slots[s][1]; other.append(('Шум',rect(l[0]+100,l[1]+36)))
        if f=='swap':
            a,b=list(combinations(range(4),2))[index]
            slots[0,a][0],slots[0,b][0]=slots[0,b][0],slots[0,a][0]
    words=Counter(other); gold=[]; empty=[]
    for role,lb,fr in slots.values():
        words[role[1],lb]+=1
        if not fr:
            empty.append(lb); continue
        words[role[2],fr[0]]+=1
        for b in fr[1:]: words['Вела',b]+=1
        gold.append([role[0],lb,span(fr),fr])
    size=(max(1600,220*n+300),rows*160+120)
    return dict(words=words, gold=gold, empty=empty, notes=Counter(other), size=size,angle=angle)

def check_page(p,ref):
    assert tuple(p['size'])==ref['size'] and p['angle']==ref['angle']
    assert straight(p)==ref['words'], 'physical words or positions'
    assert sorted(map(freeze,p['gold']))==sorted(map(freeze,ref['gold'])), 'registry'
    assert sorted(map(tuple,p['empty']))==sorted(ref['empty']), 'empty slots'
    w,h=p['size'][::-1] if p['angle']%180 else p['size']
    assert len({tuple(b) for _,b in p['physical']})==len(p['physical'])
    for s,b in p['physical']:
        assert s and all(type(i) is int for i in b)
        assert 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h
        assert turn(unturn(b,p['size'],p['angle']),p['size'],p['angle'])==tuple(b)
    assert Counter((s,turn(b,p['size'],p['angle'])) for (s,b),n in ref['words'].items() for _ in range(n))==Counter((s,tuple(b)) for s,b in p['physical'])

def obs(p):
    text=[]; boxes=[]
    for s,b in sorted(straight(p),key=lambda q:(q[1][1],q[1][0],q[0])):
        x,y,r,t=b
        if text: text.append('\n'); boxes.append(None)
        text.append(s)
        boxes.extend((x+(r-x)*i//len(s),y,x+(r-x)*(i+1)//len(s),t) for i in range(len(s)))
    return ''.join(text),boxes

def entries(c):
    return [[[k,list(l),list(v)],n] for (k,l,v),n in sorted(c.items())]

def resolve(p,ref):
    text,boxes=obs(p); a=p['angle']; size=p['size']
    truth=Counter((k,turn(l,size,a),turn(v,size,a)) for k,l,v,fr in ref['gold'])
    empty={turn(b,size,a) for b in ref['empty']}
    notes={turn(b,size,a) for _,b in ref['notes']}
    def contained(v,n):
        return v[0]<=n[0]<n[2]<=v[2] and v[1]<=n[1]<n[3]<=v[3]
    pred={}
    for m in methods.METHODS:
        physical=Counter(methods.run(m,text,boxes,size,[],a)['pairs'])
        upright=Counter(methods.run(m,text,boxes,size,[],0)['pairs'])
        assert physical==Counter((k,turn(l,size,a),turn(v,size,a)) for k,l,v in upright.elements()), 'inverse rotation'
        pred[m]=physical
    bf=pred['46a']-truth; bt=pred['46a']&truth
    output={}
    for m,c in pred.items():
        right=c&truth; wrong=c-truth; missed=truth-c
        output[m]=dict(tp=sum(right.values()),fp=sum(wrong.values()),fn=sum(missed.values()),
            fp_list=entries(wrong),fn_list=entries(missed),
            new_fp=entries(wrong-bf),gone_fp=entries(bf-wrong),gained=entries(right-bt),lost=entries(bt-right),
            empty=sum(n for (k,l,v),n in c.items() if l in empty),
            note_assignments=entries(Counter({q:n for q,n in c.items() if any(contained(q[2],b) for b in notes)})))
    return output

def verify_metric(actual,expected):
    assert actual==expected

def main():
    data=json.loads((HERE.parent/'luna/inputs.json').read_text())
    saved=json.loads((HERE.parent/'luna/metrics.json').read_text())
    result=dict(mutations={},metric_differences=[],physical_unique=0,normalized_unique=0)
    def reject(name,fn,*args):
        try: fn(*args)
        except AssertionError: result['mutations'][name]=result['mutations'].get(name,0)+1
        else: raise AssertionError('mutation accepted '+name)
    singles=data['singles']; pairs=data['pairs']
    assert len(singles)==len(saved['singles'])==len(saved['clean'])==50
    result['physical_unique']=len(set(raw(s['probe']) for s in singles))
    result['normalized_unique']=len(set(freeze(sorted(straight(s['probe']))) for s in singles))
    assert result['physical_unique']==50
    result['clean_unique']=len(set(raw(s['clean']) for s in singles))
    result['input_overlap_areas']=[]
    totals={m:[0,0,0] for m in methods.METHODS}
    joint={m:[0,0,0] for m in methods.METHODS}
    def compare_metrics(actual, expected, key):
        for m in methods.METHODS:
            for field in expected[m]:
                if expected[m][field]!=actual[m][field]:
                    result['metric_differences'].append([key,m,field,actual[m][field],expected[m][field]])
    for offset,s in enumerate(singles):
        f=FACTORS[offset//5]; i=offset%5
        assert (s['factor'],s['index'])==(f,i)
        p,c=s['probe'],s['clean']
        a=LEVELS['rotation'][i] if f=='rotation' else 0
        n=3 if f=='sections' or f=='rotation' and i>=3 else 4
        rows=1 if f=='sections' else 3 if f=='rotation' and i>=3 else 2
        rc=registry(n,rows)
        rp=registry(LEVELS['columns'][i] if f=='columns' else n,
                    i+2 if f=='sections' else rows,(f,),index=i,angle=a)
        check_page(c,rc); check_page(p,rp)
        assert raw(c)!=raw(p)
        reject('clean_replacement',check_page,c,rp)
        bad=deepcopy(p);bad['gold'][0][0]='БРАК'
        reject('class',check_page,bad,rp)
        bad=deepcopy(p);bad['physical'][0][1][2]=bad['physical'][0][1][0]
        reject('zero_width',check_page,bad,rp)
        bad=deepcopy(p);bad['physical'][0][1][0]=-1
        reject('outside',check_page,bad,rp)
        if f=='swap':
            # Verify evidence describes both exchanged triples.
            a1,b1=list(combinations(range(4),2))[i]
            expected_slots=[dict(slot=[0,col],before=rc['gold'][col][:3],after=rp['gold'][col][:3]) for col in (a1,b1)]
            assert freeze(s['swap_slots'])==freeze(expected_slots)
            bad=deepcopy(c);bad['gold'].reverse()
            reject('swap_id_only',check_page,bad,rp)
        if f=='overlap':
            v=rp['gold'][0][3][0]; note=next(b for _,b in rp['notes'])
            result['input_overlap_areas'].append(area(note,v))
            for d,kind in ((64-(v[2]-note[0]),'touch'),(1,'area_step')):
                # Touch and one-pixel x translation are distinct from correct level.
                bad=deepcopy(p); rec=next(x for x in bad['physical'] if x[0]=='Заметка')
                shift=v[2]-note[0] if kind=='touch' else d
                rec[1][0]+=shift;rec[1][2]+=shift
                reject(kind,check_page,bad,rp)
            bad=deepcopy(p);rec=next(x for x in bad['physical'] if x[0]=='Заметка')
            rec[1][1]+=20;rec[1][3]+=20
            reject('overlap_down',check_page,bad,rp)
        if f=='duplicate':
            bad=deepcopy(p); note=next(b for _,b in rp['notes'])
            rec=next(x for x in bad['physical'] if tuple(x[1])==note);rec[0]='Другое'
            reject('wrong_duplicate',check_page,bad,rp)
            bad=deepcopy(p);bad['physical']=[x for x in bad['physical'] if tuple(x[1])!=note]
            reject('missing_duplicate',check_page,bad,rp)
        if f=='rotation':
            assert turn((20,40,60,80),p['size'],360)==(20,40,60,80)
            if a in (90,270):
                bad=deepcopy(p);bad['angle']=360-a
                reject('rotation_sign',check_page,bad,rp)
        if f=='wrap':
            bad=deepcopy(p); v=next(g for g in bad['gold'] if len(g[3])==2);v[2][3]-=1
            reject('short_wrap',check_page,bad,rp)
        m=resolve(p,rp); cm=resolve(c,rc)
        compare_metrics(saved['singles'][offset],m,['probe',offset])
        compare_metrics(saved['clean'][offset],cm,['clean',offset])
        for method in methods.METHODS:
            for j,k in enumerate(('tp','fp','fn')):totals[method][j]+=m[method][k]
    assert result['input_overlap_areas']==[20,40,80,160,240]
    assert len(pairs)==len(saved['pairs'])==15
    for i,(pair,(f,g)) in enumerate(zip(pairs,combinations(PAIR,2))):
        assert pair['factors']==[f,g] and len(pair['states'])==len(saved['pairs'][i]['states'])==4
        measured=[]
        for j,(p,fx) in enumerate(zip(pair['states'],((),(f,),(g,),(f,g)))):
            ref=registry(4,2,fx,paired=True,angle=90 if 'rotation' in fx else 0)
            check_page(p,ref)
            if j==3:
                for other in pair['states'][1:3]:reject('pair_lost_factor',check_page,other,ref)
                if 'overlap' in fx:
                    note=next(b for _,b in ref['notes'] if _=='Заметка')
                    assert area(note,ref['gold'][1][3][0])==80
            value=resolve(p,ref); measured.append(value)
            compare_metrics(saved['pairs'][i]['states'][j],value,['pair',i,j])
        for m in methods.METHODS:
            expected=sum(measured[j][m][k]*sign for j,sign in enumerate((1,-1,-1,1)) for k in ('fp','fn'))
            assert saved['pairs'][i]['interaction'][m]==expected
            for j,k in enumerate(('tp','fp','fn')):joint[m][j]+=measured[3][m][k]
    # Explicit content checks on metric replay, including equal counts but wrong triples.
    first=next(i for i,row in enumerate(saved['singles']) if row['46a']['fp_list'])
    p=singles[first]['probe']; f=singles[first]['factor']; i=singles[first]['index']
    n=3 if f=='sections' or f=='rotation' and i>=3 else 4
    rows=i+2 if f=='sections' else 3 if f=='rotation' and i>=3 else 2
    canonical=resolve(p,registry(LEVELS['columns'][i] if f=='columns' else n,rows,(f,),index=i,
                                  angle=LEVELS['rotation'][i] if f=='rotation' else 0))
    assert canonical==saved['singles'][first]
    bad=deepcopy(canonical);bad['46a']['fp_list'][0][0][2][0]+=1
    reject('fp_same_count',verify_metric,bad,canonical)
    other=next(row for row in saved['singles'] if row!=canonical)
    reject('repeated_metric',verify_metric,other,canonical)
    # Addressed 3.04 control. Inject the same exact fake prediction in both
    # angle paths; original candidate method is restored immediately afterwards.
    import importlib.util
    spec=importlib.util.spec_from_file_location('luna_review_run',HERE.parent/'luna/run.py')
    author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    dup=next(x['probe'] for x in singles if x['factor']=='duplicate')
    ref=registry(4,2,('duplicate',),index=0)
    copy_box=next(b for _,b in ref['notes'])
    k,lb,_,_=ref['gold'][0]
    injected=(k,lb,copy_box)
    original_run=methods.run
    try:
        methods.run=lambda *args,**kwargs: {'pairs':[injected]}
        original_metric=author.measure(dup)['46a']
        expected_metric=resolve(dup,ref)['46a']
    finally:
        methods.run=original_run
    assert original_metric['fp']==expected_metric['fp']==1
    assert original_metric['note_assignments']==[]
    assert expected_metric['note_assignments']==entries(Counter([injected]))
    result['duplicate_note_injection']={'factor':'duplicate','index':0,'prediction':injected,
          'actual':original_metric['note_assignments'],'expected':expected_metric['note_assignments'],
          'actual_fp':original_metric['fp'],'expected_fp':expected_metric['fp']}
    result['single_totals']=totals;result['joint_AB_totals']=joint
    result['method_count_per_case']=len(methods.METHODS)
    result['independent_method_calls']=2*7*(50+50+15*4)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2))

if __name__=='__main__':main()
