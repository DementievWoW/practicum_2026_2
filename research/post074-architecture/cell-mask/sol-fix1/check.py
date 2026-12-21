"""Independent repeat of previous Sol reconstruction plus new addressed physical controls."""
import collections,contextlib,io,json,re,runpy,sys
from pathlib import Path
H=Path(__file__).resolve().parent
N=H.parent
sys.path.insert(0,str(N/'sol'))
import check as previous
sys.path.insert(0,str(N/'luna'))
from masklab import infer
from raster import encode,components

def physical(rows,w):
    groups=previous.separate(rows,w)
    observed,_=components(rows,w)
    assert groups==collections.Counter(previous.trace_pixels(r['rects'],w,len(rows)) for r in observed)
    for r in observed:
        mask=previous.trace_pixels(r['rects'],w,len(rows)); ys=[i for i,v in enumerate(mask) if v]
        b=[min((mask[y]&-mask[y]).bit_length()-1 for y in ys),min(ys),max(mask[y].bit_length() for y in ys),max(ys)+1]
        assert r['box']==b and r['area']==sum(v.bit_count() for v in mask)
        assert r['rectangle']==(r['area']==previous.area(b)) and r['edge']==any((b[0]==0,b[1]==0,b[2]==w,b[3]==len(rows)))
    return groups

def main():
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): previous.main()
    prior=json.loads(buf.getvalue()); assert prior==json.loads((N/'sol/check.json').read_text())
    independent_previous=runpy.run_path(str(N/'sol/probes.py'))['geometry_control']()
    independent_previous=json.loads(json.dumps(independent_previous,ensure_ascii=False))
    assert independent_previous==json.loads((N/'sol/probes.json').read_text())['independent_controls']
    original=json.loads((N/'luna/inputs.json').read_text()); results=json.loads((N/'luna/results.json').read_text())
    def counters(rows,w):
        n=[len(re.findall('0+',format(v,f'0{w}b'))) for v in rows]
        return dict(pixels=w*len(rows),intervals=sum(n),comparisons=sum(a*b for a,b in zip(n,n[1:])))
    diagnostics=collections.Counter()
    for p,t in zip(original['physical'],results['traces']):
        ops=counters(previous.decode(p['mask']),p['size'][0]); assert ops==t['operations']; diagnostics.update(ops)
    transformed_diagnostics=collections.Counter()
    for t in results['transforms']:
        ops=counters(previous.decode(t['mask']),t['size'][0]); assert ops==t['operations']; transformed_diagnostics.update(ops)
    c=json.loads((N/'luna-fix1/controls.json').read_text()); rec=c['pair403']; w,h=rec['size']; assert (w,h)==(1800,460)
    rows=[0]*h
    for a,b in [(110,210),(330,475),(770,920)]:
        for y in range(30,110): rows[y]|=previous.rectmask(a,b) if y in (30,109) else (1<<a)|(1<<(b-1))
    physical(rows,w)
    city=['ГОРОД',[120,40,184,60],[120,76,184,96]]; bank=['БАНК',[340,40,404,60],[340,76,404,96]]; country=['СТРАНА',[780,40,844,60],[780,76,844,96]]
    expected_combinations={(a,b) for a in (False,True) for b in (False,True)}; pair=[]
    for r in rec['records']:
        filled,overlap=r['filled'],r['overlap']; expected_combinations.remove((filled,overlap))
        words=r['words']; assert ['Гражданство',country[1]] in words
        assert any(b==country[2] for s,b in words)==filled
        note=next(b for s,b in words if s=='Заметка'); area=previous.intersection(note,bank[2]); assert area==r['overlap_pixels']==(80 if overlap else 0)
        expected=[city]+([] if overlap else [bank])+([country] if filled else [])
        assert collections.Counter(map(previous.freeze,expected))==collections.Counter(map(previous.freeze,r['expected']))==collections.Counter(map(previous.freeze,r['observed']))
        out,t=infer(words,[w,h],encode(rows)); assert collections.Counter(map(previous.freeze,out['mask']))==collections.Counter(map(previous.freeze,expected))
        pair.append(dict(filled=filled,overlap=overlap,area=area,triples=expected))
    assert not expected_combinations
    template=[127,65,127,65,127]; assert c['gap409']['template']==template and len(physical(template,7))==2
    control={(x,y) for y,row in enumerate(template) for x in range(7) if row>>x&1}; hist=collections.Counter(); types=collections.Counter()
    for r in c['gap409']['records']:
        x,y=r['pixel']; control.remove((x,y)); rows=template[:]; rows[y]^=1<<x
        g=physical(rows,7); n=len(g); hist[n]+=1
        typ='internal-divider' if y==2 and 0<x<6 else 'corner' if x in (0,6) and y in (0,4) else 'junction' if x in (0,6) and y==2 else 'outer-horizontal' if y in (0,4) else 'outer-vertical'; types[typ]+=1
        assert r['subtype']==typ and r['components']==n
        parts=collections.Counter(tuple(sum(1<<xx for xx,yy in p['pixels'] if yy==j) for j in range(5)) for p in r['regions']); assert parts==g
        for p in r['regions']: assert p['edge']==any(x in (0,6) or y in (0,4) for x,y in p['pixels'])
        assert sorted(len(p['pixels']) for p in r['regions'])==r['areas']
        assert sorted(len(p['pixels']) for p in r['regions'] if p['edge'])==r['edge']
        if typ=='internal-divider': assert n==1
    assert not control and hist=={1:5,2:14,3:6}
    thickness=[]
    for t in (1,2,3):
        rows=[0]*19
        for y in range(2,16):
            rows[y]=previous.rectmask(3,18) if y<2+t or y>=16-t or 8<=y<8+t else previous.rectmask(3,3+t)|previous.rectmask(18-t,18)
        g=physical(rows,21); areas=sorted(sum(v.bit_count() for v in m) for m in g if all(not (v&((1<<20)|1)) for v in m) and not m[0] and not m[-1]); assert areas==[r['interior_areas'] for r in c['live_thickness'] if r['thickness']==t][0]; assert sum(areas)==(15-2*t)*(14-3*t)
        alternate=rows[:]; alternate[8]^=1<<(4+t); physical(alternate,21); thickness.append([t,areas])
    print(json.dumps(dict(prior=prior,prior_independent_controls=independent_previous,pair403=pair,gaps=dict(hist=hist,types=types,unique=25),thickness=thickness,diagnostic_operations=dict(original=diagnostics,transformed=transformed_diagnostics)),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__':main()
