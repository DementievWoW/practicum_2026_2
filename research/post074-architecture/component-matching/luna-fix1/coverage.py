"""Independent row coverage and zero-edge audit on the frozen observations."""
import copy,json,re,statistics
from pathlib import Path
from corpus import observation
from experiment import infer,columns
H=Path(__file__).resolve().parent
def norm(x): return json.loads(json.dumps(x,ensure_ascii=False))
def union(bs): return (min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs))
def cells(text,boxes):
    words=[]
    for match in re.finditer(r'\S+',text):
        bs=[b for b in boxes[match.start():match.end()] if b]
        if bs: words.append((match[0],union(bs)))
    if not words: return 0,[]
    h=statistics.median(b[3]-b[1] for _,b in words)
    rows=[]
    for word in sorted(words,key=lambda a:a[1][1]+a[1][3]):
        if not rows or sum(word[1][i] for i in (1,3))-sum(rows[-1][0][1][i] for i in (1,3))>1.35*h: rows.append([])
        rows[-1].append(word)
    out=[]
    for row in rows:
        groups=[]
        for word in sorted(row,key=lambda a:(a[1],a[0])):
            if not groups or word[1][0]-groups[-1][-1][1][2]>2.5*h: groups.append([])
            groups[-1].append(word)
        out.append([(' '.join(s for s,b in g),union([b for s,b in g])) for g in groups])
    return h,out

def expected(text,boxes):
    h,rows=cells(text,boxes); labels=[]
    for i,row in enumerate(rows):
        if any(':' not in s and columns.field(s) for s,b in row): labels.append(i)
    groups=[]; outside=[]
    if not labels:
        return h,[],[dict(text=s,box=b,reason='no_label') for row in rows for s,b in row]
    for row in rows[:labels[0]]:
        outside.extend(dict(text=s,box=b,reason='before_first_label') for s,b in row)
    for k,i in enumerate(labels):
        top=[(s,b) for s,b in rows[i] if ':' not in s and columns.field(s)]
        outside.extend(dict(text=s,box=b,reason='nonlabel_on_header') for s,b in rows[i] if (s,b) not in top)
        end=labels[k+1] if k+1<len(labels) else len(rows)
        values=sorted((s,b) for row in rows[i+1:end] for s,b in row)
        # Production sorts Cell by box, then text.
        values=sorted(values,key=lambda a:(a[1],a[0]))
        groups.append((top,values))
    return h,groups,outside

def verify(text,boxes,trace):
    h,groups,outside=expected(text,boxes)
    assert norm(outside)==trace['outside']
    assert len(groups)==len(trace['groups'])
    zero_count=0; isolated=0
    for (labels,values),g in zip(groups,trace['groups']):
        raw=g['raw']; joined=g['joined']
        assert norm(labels)==raw['labels']==joined['labels']
        assert norm(values)==raw['values']
        available={tuple(b):s for s,b in values}
        for a,b,u in g['merge_fragments']:
            sa=available.pop(tuple(a)); sb=available.pop(tuple(b))
            assert tuple(u)==union([a,b]); available[tuple(u)]=sa+' '+sb
        assert {(s,tuple(b)) for s,b in joined['values']}=={(s,b) for b,s in available.items()}
        for graph in (raw,joined):
            w=graph['matrix']; ls=graph['labels']; vs=graph['values']; zeros=[]
            assert len(w)==len(ls)
            for i,(s,a) in enumerate(ls):
                assert len(w[i])==len(vs)
                for j,(t,b) in enumerate(vs):
                    dx=abs(a[0]-b[0]); dy=b[1]-a[3]
                    valid=bool(columns.valid(columns.field(s),t)); islabel=bool(columns.field(t))
                    reasons=[]
                    if 2*dx>11*h: reasons.append('dx')
                    if 10*dy<h or dy>5*h: reasons.append('dy')
                    if not valid: reasons.append('invalid')
                    if islabel: reasons.append('label_as_value')
                    weight=0 if reasons else int(12*h-2*dx)
                    assert w[i][j]==weight
                    if not weight:
                        zeros.append(dict(edge=[i,j],dx=dx,dy=dy,valid=valid,label_as_value=islabel,reasons=reasons))
            assert zeros==graph['zeros']; zero_count+=len(zeros)
            if not vs:
                assert graph['weight']==0 and not graph['forced']
                assert len(graph['components'])==len(ls)
                assert all(len(c['left'])==1 and not c['right'] for c in graph['components'])
                isolated+=len(ls)
    return zero_count,isolated

def main():
    data=json.loads((H/'inputs.json').read_text()); results=json.loads((H/'results.json').read_text())
    count=isolated=0
    for p,t in zip(data['physical'],results['traces']):
        z,i=verify(*observation(p),t); count+=z; isolated+=i
    def reject(t):
        try: verify(*observation(data['physical'][1]),t)
        except (AssertionError,KeyError,IndexError,ValueError): return
        raise AssertionError('mutation accepted')
    t=copy.deepcopy(results['traces'][1]); assert t['groups']; t['groups'].pop(); reject(t)
    t=copy.deepcopy(results['traces'][1]); t['groups'][0]['raw']['labels'][0][1][0]+=1; reject(t)
    t=copy.deepcopy(results['traces'][1]); t['groups'][0]['raw']['components'].append(t['groups'][0]['raw']['components'][0]); reject(t)
    t=copy.deepcopy(results['traces'][1]); t['groups'][0]['raw']['labels'].append(t['groups'][0]['raw']['labels'][0]); reject(t)
    t=copy.deepcopy(results['traces'][1]); t['outside'].append(dict(text='orphan',box=[1,2,3,4],reason='no_label')); reject(t)
    idx=next(i for i,t in enumerate(results['traces']) if any(g['raw']['zeros'] for g in t['groups']))
    t=copy.deepcopy(results['traces'][idx]); z=next(g['raw']['zeros'][0] for g in t['groups'] if g['raw']['zeros'])
    z['reasons']=['invented']
    try: verify(*observation(data['physical'][idx]),t)
    except AssertionError: pass
    else: raise AssertionError('false reason accepted')
    print(json.dumps(dict(physical=112,zero_edges_both_modes=count,isolated_empty_left_both_modes=isolated,mutations_rejected=6),sort_keys=True))
if __name__=='__main__': main()
