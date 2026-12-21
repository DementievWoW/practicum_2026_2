import hashlib,json,re,sys
from pathlib import Path
from collections import Counter,defaultdict,deque
from itertools import product
H=Path(__file__).resolve().parent
L=H.parent/'luna'

def load(name): return json.loads((L/name).read_text())
def freeze(v): return tuple(freeze(x) for x in v) if isinstance(v,list) else v
def decode(v):
    assert isinstance(v,list) and all(type(n) is int and n>0 and isinstance(s,str) and int(s,16)>=0 for n,s in v)
    return [int(s,16) for n,s in v for _ in range(n)]
def sha(rows,w): return hashlib.sha256(b''.join(r.to_bytes((w+7)//8,'little') for r in rows)).hexdigest()
def rectmask(a,b): return ((1<<(b-a))-1)<<a
def area(b): return (b[2]-b[0])*(b[3]-b[1])
def intersection(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def bbox(bs): return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
def trace_pixels(rects,w,h):
    z=[0]*h
    for a,b,c,d in rects:
        assert 0<=a<c<=w and 0<=b<d<=h
        for y in range(b,d):
            v=rectmask(a,c); assert not z[y]&v; z[y]|=v
    return tuple(z)
def separate(rows,w):
    # Independent graph flood over maximal horizontal stretches. A regex finds
    # all free stretches; sweep adjacent rows to construct undirected edges.
    spans=[]; adj=defaultdict(list); prior=[]
    for y,row in enumerate(rows):
        cur=[]
        for m in re.finditer('0+',format(row,f'0{w}b')[::-1]):
            a,b=m.span(); i=len(spans); spans.append((y,a,b)); cur.append((a,b,i))
        j=k=0
        while j<len(prior) and k<len(cur):
            a,b,u=prior[j]; c,d,v=cur[k]
            if max(a,c)<min(b,d): adj[u].append(v); adj[v].append(u)
            if b<=d:j+=1
            if d<=b:k+=1
        prior=cur
    pending=set(range(len(spans))); out=[]
    while pending:
        root=pending.pop(); q=[root]; bits=[0]*len(rows)
        while q:
            i=q.pop(); y,a,b=spans[i]; bits[y]|=rectmask(a,b)
            for k in adj[i]:
                if k in pending: pending.remove(k); q.append(k)
        out.append(tuple(bits))
    return Counter(out)
def specification(li,n,scenario):
    labels=(('ГОРОД','Город','Мелвия'),('БАНК','Банк','Неварий'),('ДОЛЖНОСТЬ','Должность','Тирвек'),('СТРАНА','Гражданство','Эльвина')) if li==0 else (('ГОРОД','City','Meloria'),('БАНК','Bank','Nevrant'),('ДОЛЖНОСТЬ','Occupation','Tirvelor'),('СТРАНА','Citizenship','Elvania'))
    w=40+180*n; rows=[0]*144; words=[]; neighbors=[]; case=n//2
    for j in range(n):
        x=20+180*j
        if j!=case or scenario!='G':
            for y in range(16,128): rows[y]|=rectmask(x,x+160) if y in (16,127) else (1<<x)|(1<<(x+159))
        if j==case and scenario in 'ADEF':
            y=52 if scenario in 'AE' else 90
            rows[y]|=rectmask(x+1,x+159)
            if scenario in 'EF': rows[y]^=1<<(x+80)
        def add(text,y):
            b=[x+12,y,x+12+6*len(text),y+16]; words.append([text,b]); return b
        k,s,v=labels[j%4]
        if j==case and scenario=='H':
            k,s,v=labels[0]; l=add(s,24); q=add(labels[1][1],44); a=add(v,76)
            options=[('a',[[k,l,a,[a]]],[q]),('b',[[labels[1][0],q,a,[a]]],[l])]; continue
        l=add(s,26); a=add(v,64); single=[k,l,a,[a]]
        if j!=case: neighbors.append(single); continue
        if scenario in 'CDF':
            b=add('Фарвен' if not li else 'Farven',96); long=[k,l,bbox([a,b]),[a,b]]
        if scenario=='A': options=[('',[],[l])]
        elif scenario in 'BEG': options=[('a',[],[l]),('b',[single],[])]
        elif scenario=='C': options=[('',[long],[])]
        elif scenario=='D': options=[('',[single],[])]
        else: options=[('a',[single],[]),('b',[long],[])]
    return w,rows,words,[(suffix,sorted(neighbors+g,key=freeze),e) for suffix,g,e in options]
def verify_partition(rows,w,rooms,words,regions):
    h=len(rows); expected=separate(rows,w); actual=[]
    for r in rooms:
        m=trace_pixels(r['rects'],w,h); actual.append(m)
        ys=[y for y,v in enumerate(m) if v]; b=[min((m[y]&-m[y]).bit_length()-1 for y in ys),min(ys),max(m[y].bit_length() for y in ys),max(ys)+1]
        a=sum(x.bit_count() for x in m)
        assert (r['box'],r['area'],r['edge'],r['rectangle'])==(b,a,any((b[0]==0,b[1]==0,b[2]==w,b[3]==h)),a==area(b))
    assert Counter(actual)==expected
    calc=[]
    for i,(s,b) in enumerate(words):
        x,y,X,Y=b; word=rectmask(x,X); count=lambda m:sum((v&word).bit_count() for v in m[y:Y]); a=area(b)
        hits=[[j,c,'full' if c==a else 'partial'] for j,m in enumerate(actual) if (c:=count(m))]
        calc.append(dict(word=i,text=s,box=b,area=a,ink=count(rows),regions=hits,full_region=next((j for j,c,t in hits if t=='full'),None)))
    assert calc==regions
    return actual

def verify_trace(words,rows,w,trace,regions):
    # Independent semantic reconstruction from pixel membership, not saved decisions.
    sys.path.insert(0,str(L.parents[3]/'scripts/ner')) if False else None
    from cpu90_candidate import columns
    h=len(rows)
    labelmap={'Город':'ГОРОД','City':'ГОРОД','Банк':'БАНК','Bank':'БАНК',
              'Должность':'ДОЛЖНОСТЬ','Occupation':'ДОЛЖНОСТЬ',
              'Гражданство':'СТРАНА','Citizenship':'СТРАНА'}
    for rid,entry in enumerate(trace):
        room=entry['room']; assert entry['id']==rid
        if room['edge']:
            assert entry==dict(id=rid,room=room,words=[],bad=[],labels=[],
                               reason='edge',fragments=[],selected=None)
            continue
        pixels=trace_pixels(room['rects'],w,h)
        # One-pixel 4-neighbour dilation of the actual component.
        near=[v|(v<<1)|(v>>1)|(pixels[y-1] if y else 0)|
              (pixels[y+1] if y+1<h else 0) for y,v in enumerate(pixels)]
        inside=[]; bad=[]
        for (s,b),m in zip(words,regions):
            x,y,X,Y=b; word=rectmask(x,X)
            n=sum((pixels[yy]&word).bit_count() for yy in range(y,Y))
            ink=any(rows[yy]&word for yy in range(y,Y))
            if not n:
                if ink and any(near[yy]&word for yy in range(y,Y)): bad.append([s,b])
            elif n!=area(b) or not room['rectangle'] or ink: bad.append([s,b])
            else: inside.append([s,b])
        labs=[v for v in inside if v[0] in labelmap]
        conflicts=[[a,b] for j,a in enumerate(inside) for b in inside[j+1:]
                   if intersection(a[1],b[1])>0]
        fr=[]; selected=None; why=None
        if not room['rectangle'] or bad: why='boundary'
        elif conflicts: why='word-overlap'
        elif len(labs)!=1: why='label-count'
        else:
            label,lb=labs[0]
            fr=sorted([v for v in inside if v[0] not in labelmap],key=lambda v:(v[1][1],v[1][0]))
            if not fr or any(b[1]<=lb[3] for _,b in fr): why='no-lower-value'
            elif not columns.valid(labelmap[label],' '.join(s for s,_ in fr)): why='invalid'
            else: selected=[labelmap[label],lb,bbox([b for _,b in fr])]
        expected=dict(id=rid,room=room,words=inside,bad=bad,labels=labs,reason=why,
                      fragments=fr,selected=selected,conflicts=conflicts)
        assert freeze(entry)==freeze(expected)
    return True

def baseline(words):
    # Rebuild the text/character-box interface of the frozen predecessor.
    sys.path[:0]=[str(L.parents[1]),str(L.parents[1]/'component-matching/luna-fix2')]
    import experiment
    from cpu90_candidate import columns
    chunks=[]; boxes=[]
    for word,b in sorted(words,key=lambda a:(a[1][1],a[1][0],a[0])):
        if chunks: boxes.append(None)
        chunks.append(word)
        x,y,X,Y=b
        boxes.extend([x+(X-x)*i//len(word),y,x+(X-x)*(i+1)//len(word),Y] for i in range(len(word)))
    text='\n'.join(chunks)
    base=columns.parts(text,boxes)
    prev,_=experiment.infer(text,boxes)
    return Counter(map(freeze,base)),Counter(map(freeze,prev['hybrid']))

def inverse_box(b,w,h,angle,dx,dy):
    ow,oh=(h,w) if angle%180 else (w,h)
    z=[b[0]-dx,b[1]-dy,b[2]-dx,b[3]-dy]
    return transform(z,ow,oh,(-angle)%360,0,0)

def normalize_rooms(rooms,w,h,angle,dx,dy):
    ow,oh=(h,w) if angle%180 else (w,h)
    result=[]
    for room in rooms:
        rects=[]
        for a,b,c,d in room['rects']:
            a,b,c,d=max(0,a-dx),max(0,b-dy),min(ow,c-dx),min(oh,d-dy)
            if a<c and b<d:
                rects.append(transform([a,b,c,d],ow,oh,(-angle)%360,0,0))
        if rects: result.append(trace_pixels(rects,w,h))
    return Counter(result)

def merge_policy(base,groups):
    def clash(a,b): return any(intersection(x,y) for x in a[1:] for y in b[1:])
    free=[]; blocked=0
    for p in sorted(set(p for group in groups for p in group)):
        if p in base: continue
        if intersection(p[1],p[2]) or any(clash(p,b) for b in base): blocked+=1
        else: free.append(p)
    accepted=[]
    for p in free:
        if any(p!=q and clash(p,q) for q in free): blocked+=1
        else: accepted.append(p)
    return Counter(base+accepted),blocked

def triples(value):
    c=Counter()
    for k,l,v,n in value: c[freeze([k,l,v])]+=n
    return c

def transform(b,w,h,a,dx,dy):
    x,y,X,Y=b
    z={0:(x,y,X,Y),90:(h-Y,x,h-y,X),180:(w-X,h-Y,w-x,h-y),270:(y,w-X,Y,w-x)}[a]
    return [v+(dx if i%2==0 else dy) for i,v in enumerate(z)]

def verify(d,r):
    before=load('before/inputs.json'); oldr=load('before/results.json'); replacement=load('value-replacement.json')['mapping']
    assert set(replacement).isdisjoint(replacement.values()) and all(len(a)==len(b) for a,b in replacement.items())
    assert before['registry']==d['registry'] and len(d['physical'])==48 and len(r['traces'])==48
    assert [a['methods'] for a in oldr['metrics']]==[a['methods'] for a in r['metrics']]
    assert [x['id'] for x in load('id-evidence.json')]==[f'{g}.{j:02}' for g in range(1,6) for j in range(1,11)]
    sys.path.insert(0,str(L.parents[3]/'scripts/ner'))
    assert len(d['physical'])==len(r['traces'])==48 and len(r['transforms'])==64
    methods={'base','component','mask','mask_hybrid','common_hybrid'}
    changed=0; totals=defaultdict(Counter); strata=defaultdict(Counter); count=Counter(); basepred={}; directpred={}; spec=[]
    for i,(li,n,c) in enumerate(product((0,1),(1,5,7),'ABCDEFGH')):
        w,rows,words,options=specification(li,n,c); p=d['physical'][i]; t=r['traces'][i]
        assert p['size']==[w,144] and p['words']==words and decode(p['mask'])==rows and p['pixel_sha256']==sha(rows,w)
        b=before['physical'][i]; assert all(b[k]==p[k] for k in ('size','mask','pixel_sha256'))
        assert p['words']==[[replacement.get(s,s),box] for s,box in b['words']]; changed+=sum(s!=q for (s,_),(q,_) in zip(b['words'],words))
        assert all(not intersection(b,b2) for j,(_,b) in enumerate(words) for _,b2 in words[j+1:])
        actual=verify_partition(rows,w,[a['room'] for a in t['rooms']],words,t['word_regions'])
        verify_trace(words,rows,w,t['rooms'],t['word_regions'])
        assert set(t)=={'rooms','word_regions','operations','conflicts'}
        assert t['operations']['pixels']==w*144
        count.update(components=len(actual),ink=sum(x.bit_count() for x in rows),closed_rectangles=sum(not a['room']['edge'] and a['room']['rectangle'] for a in t['rooms']))
        # Independent direct result from known cell geometry and observed contents.
        expected=[]
        labelmap={'Город':'ГОРОД','City':'ГОРОД','Банк':'БАНК','Bank':'БАНК','Должность':'ДОЛЖНОСТЬ','Occupation':'ДОЛЖНОСТЬ','Гражданство':'СТРАНА','Citizenship':'СТРАНА'}
        for j,comp in enumerate(t['rooms']):
            room=comp['room']; full=[x for x,m in zip(words,t['word_regions']) if m['full_region']==j]
            if room['edge']: assert comp['reason']=='edge' and comp['selected'] is None; continue
            if not room['rectangle']: assert comp['reason']=='boundary' and comp['selected'] is None; continue
            labs=[x for x in full if x[0] in labelmap]; fr=[q for q in full if q[0] not in labelmap]; assert comp['words']==full and comp['labels']==labs and comp['bad']==[]
            if len(labs)!=1: assert comp['reason']=='label-count' and comp['selected'] is None; continue
            assert comp['fragments']==fr
            if not fr: assert comp['reason']=='no-lower-value' and comp['selected'] is None; continue
            assert all(b[1]>labs[0][1][3] for s,b in fr)
            p3=[labelmap[labs[0][0]],labs[0][1],bbox([b for s,b in fr])]; expected.append(freeze(p3)); assert comp['selected']==p3 and comp['reason'] is None
        directpred[i]=Counter(expected)
        for suffix,g,e in options: spec.append((i,f'{li}.{n}.{c}{suffix}',g,e))
    assert len(spec)==len(d['registry'])==len(r['metrics'])==78
    for (i,c,g,e),reg,rec in zip(spec,d['registry'],r['metrics']):
        assert (i,c)==(reg['input'],reg['case'])==(rec['input'],rec['case']); assert g==sorted(reg['gold'],key=freeze) and e==reg['empty']
        G=Counter(freeze(a[:3]) for a in g); count['gold']+=sum(G.values()); owned={freeze(b) for k,l,v,fr in g for b in [l,*fr]}|set(map(freeze,e))
        unowned=[[s,b] for s,b in d['physical'][i]['words'] if freeze(b) not in owned]; assert rec['unowned_registry']==unowned
        t=r['traces'][i]
        assert set(rec['methods'])==methods
        for v in rec['methods'].values():
            for entries in [v['predictions'],v['false'],v['missed']]+[v[b][k] for b in ('base','component') for k in ('gain','loss','new_fp','gone_fp')]:
                assert all(type(n) is int and n>0 for _,_,_,n in entries)
                assert len(triples(entries))==len(entries)
        P={m:triples(v['predictions']) for m,v in rec['methods'].items()}; assert P['mask']==directpred[i] and P['base']==Counter() and P['mask_hybrid']==P['mask'] and P['common_hybrid']==P['mask']&P['component']
        if i not in basepred:
            bb,bc=baseline(d['physical'][i]['words'])
            assert P['base']==bb and P['component']==bc
        direct=[freeze(x['selected']) for x in t['rooms'] if x['selected'] is not None]
        assert P['mask']==Counter(direct)
        base=list(P['base'].elements()); comp=list(P['component'].elements())
        hybrid,blocked=merge_policy(base,[direct])
        common,cc=merge_policy(base,[[x for x in direct if x in comp]])
        assert P['mask_hybrid']==hybrid and P['common_hybrid']==common and t['conflicts']==[blocked,cc]
        if i in basepred: assert P==basepred[i]
        basepred[i]=P
        for m,v in rec['methods'].items():
            p=P[m]; T=p&G; F=p-G; N=G-p
            cnt=Counter(tp=sum(T.values()),fp=sum(F.values()),fn=sum(N.values())); assert all(v[k]==a for k,a in cnt.items()); assert triples(v['false'])==F and triples(v['missed'])==N
            for b in ('base','component'):
                Q=P[b]; t=Q&G; f=Q-G
                for name,expected in [('gain',T-t),('loss',t-T),('new_fp',F-f),('gone_fp',f-F)]:
                    assert triples(v[b][name])==expected; cnt[b+'_'+name]=sum(expected.values())
            assert Counter(map(freeze,v['unassigned_hits']))==Counter(freeze([l,b,word,intersection(b,word)]) for k,l,b in p.elements() for s,word in unowned if intersection(b,word))
            assert v['empty']==sum(n for (k,l,b),n in p.items() if l in set(map(freeze,e)))
            totals[m].update(cnt); strata[c.split('.')[2][0]+'.'+m].update(cnt)
    assert count==Counter(components=262,ink=112860,closed_rectangles=202,gold=314)
    expected_transforms={(i,a,dx,dy) for i in [*range(8,16),*range(32,40)] for a,dx,dy in [(90,0,0),(180,0,0),(270,0,0),(0,7,11)]}
    for tr in r['transforms']:
        i=tr['input']; a=tr['angle']; dx,dy=tr['shift']; expected_transforms.remove((i,a,dx,dy)); p=d['physical'][i]; w,h=p['size']; W,H=(h,w) if a%180 else (w,h); W+=dx; H+=dy
        assert set(tr)=={'input','angle','shift','size','mask','pixel_sha256','words','rooms','word_regions','normalized_regions','operations','physical'}
        assert tr['size']==[W,H]; rows=[0]*H
        for y,ink in enumerate(decode(p['mask'])):
            while ink:
                x=(ink&-ink).bit_length()-1; ink&=ink-1
                X,Y,_,_=transform([x,y,x+1,y+1],w,h,a,dx,dy); rows[Y]|=1<<X
        assert decode(tr['mask'])==rows and tr['pixel_sha256']==sha(rows,W)
        words=[[s,transform(b,w,h,a,dx,dy)] for s,b in p['words']]; assert tr['words']==words
        verify_partition(rows,W,tr['rooms'],words,tr['word_regions'])
        original=r['traces'][i]['rooms']
        assert normalize_rooms(tr['rooms'],w,h,a,dx,dy)==Counter(trace_pixels(x['room']['rects'],w,h) for x in original)
        assert [[s,inverse_box(b,w,h,a,dx,dy)] for s,b in words]==p['words']
        assert set(tr['physical'])==methods
        assert tr['normalized_regions']==len(r['traces'][i]['rooms'])
        assert tr['operations']['pixels']==W*H
        assert tr['operations']['intervals']==sum(len(re.findall('0+',format(v,f'0{W}b'))) for v in rows)
        for m,ts in tr['physical'].items(): assert Counter(map(freeze,ts))==Counter(freeze([k,transform(l,w,h,a,dx,dy),transform(b,w,h,a,dx,dy)]) for k,l,b in basepred[i][m].elements())
    assert not expected_transforms and changed==226
    assert len(r['replay'])==110
    prior=json.loads((L.parents[1]/'component-matching/luna-fix2/replay.json').read_text())['records']
    assert [v[0] for v in r['replay']]==[v['tag'] for v in prior]
    for (_,m),old in zip(r['replay'],prior):
        for name,oldname in [('base','base'),('component','hybrid')]:
            assert m[name]==[old['metrics'][oldname][k] for k in ('tp','fp','fn')]
    return dict(count=count,totals=totals,strata=strata,transforms=64,changed=changed,annotations=78)
def main():
    print(json.dumps(verify(load('inputs.json'),load('results.json')),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__':main()
