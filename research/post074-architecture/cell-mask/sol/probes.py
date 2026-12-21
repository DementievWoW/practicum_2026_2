import copy,json,sys,tempfile
from collections import Counter
from pathlib import Path
from check import L,load,separate,decode,trace_pixels,rectmask,freeze
sys.path.insert(0,str(L))
import audit
from masklab import infer
from raster import encode
from controls import validate_registry

def row_rects(z,w):
    import re
    return [[m.start(),y,m.end(),y+1] for y,row in enumerate(z) for m in re.finditer('1+',format(row,f'0{w}b')[::-1])]

def geometry_control():
    rows=[0]*100; w=370
    for x,y,X,Y in [(9,7,111,91),(126,12,241,94),(255,5,366,93)]:
        for yy in range(y,Y): rows[yy]|=rectmask(x,X) if yy in (y,Y-1) else (1<<x)|(1<<(X-1))
    words=[['City',[15,14,39,30]],['Flanira',[15,49,57,65]],['Bank',[132,19,156,35]],['Vernivo',[132,52,174,68]],['Citizenship',[261,15,327,31]]]
    def run(words,rows):
        out,t=infer(words,[w,len(rows)],encode(rows)); return [list(freeze(p)) for p in out['mask']],t
    def as_set(result): return set(map(freeze,result))
    a=('ГОРОД',(15,14,39,30),(15,49,57,65)); b=('БАНК',(132,19,156,35),(132,52,174,68))
    baseline,t=run(words,rows); assert as_set(baseline)=={a,b}
    controls={ 'closed-empty-neighbor':baseline }
    # The free region starts at x=10; x=9 is the physical left border.
    shifted=copy.deepcopy(words); shifted[1][1]=[10,49,52,65]
    result,t=run(shifted,rows); assert as_set(result)=={('ГОРОД',(15,14,39,30),(10,49,52,65)),b}; controls['touch-cell-without-ink']=result
    shifted[1][1]=[9,49,51,65]
    result,t=run(shifted,rows); assert as_set(result)=={b}; controls['cross-cell-by-one-pixel']=result
    for key,more,wanted in [('two-roles',[['City',[132,36,156,48]]],{a}),('conflict',[['Zeriva',[173,52,200,68]]],{a}),('touch',[['Zeriva',[174,52,200,68]]],{a,('БАНК',(132,19,156,35),(132,52,200,68))}),('line-overlap',[['Zeriva',[240,52,246,68]]],{a})]:
        result,t=run(words+more,rows); assert as_set(result)==wanted,(key,result,wanted); controls[key]=result
    broken=rows[:]; broken[12]^=1<<200; result,t=run(words,broken); assert as_set(result)=={a}; controls['outer-gap']=result
    split=rows[:]; split[43]|=rectmask(127,240); result,t=run(words,split); assert as_set(result)=={a}; controls['split-note']=result
    split[43]^=1<<185; result,t=run(words,split); assert as_set(result)=={a}; controls['single-divider-gap']=result
    return dict(words=words,controls=controls)

def attack_suite():
    inp=load('inputs.json'); result=load('results.json'); reference=result
    attacks={}
    def add(name,fn,expected_reject=True):
        r=copy.deepcopy(reference); fn(r)
        with tempfile.TemporaryDirectory() as loc:
            audit.H=Path(loc)
            (audit.H/'inputs.json').write_text(json.dumps(inp)); (audit.H/'results.json').write_text(json.dumps(r))
            try: audit.main(); accepted=True
            except (AssertionError,ValueError,TypeError,IndexError,KeyError): accepted=False
        attacks[name]=dict(accepted=accepted,expected_reject=expected_reject)
    add('positive_unchanged',lambda r:None,False)
    add('missing_region',lambda r:r['traces'][0]['rooms'].pop())
    add('duplicate_region',lambda r:r['traces'][0]['rooms'].append(copy.deepcopy(r['traces'][0]['rooms'][-1])))
    add('wrong_bbox',lambda r:r['traces'][0]['rooms'][0]['room']['box'].__setitem__(1,1))
    add('wrong_word_owner',lambda r:r['traces'][0]['word_regions'][0].__setitem__('full_region',999))
    add('wrong_selected',lambda r:r['traces'][1]['rooms'][1]['selected'].__setitem__(0,'БАНК'))
    add('wrong_fragment',lambda r:r['traces'][1]['rooms'][1]['fragments'][0][1].__setitem__(0,33))
    add('unowned_removed',lambda r:r['metrics'][0]['unowned_registry'].clear())
    add('wrong_metric',lambda r:r['metrics'][1]['methods']['mask'].__setitem__('tp',99))
    add('physical_wrong_box',lambda r:r['transforms'][4]['physical']['mask'][0][1].__setitem__(0,999))
    add('physical_missing_method',lambda r:r['transforms'][4]['physical'].pop('mask'))
    add('duplicate_transform',lambda r:r['transforms'].__setitem__(1,copy.deepcopy(r['transforms'][0])))
    add('false_bad_trace',lambda r:r['traces'][1]['rooms'][1]['bad'].append(copy.deepcopy(r['traces'][1]['rooms'][1]['words'][0])))
    add('false_conflicts_trace',lambda r:r['traces'][1]['rooms'][1]['conflicts'].append(copy.deepcopy(r['traces'][1]['rooms'][1]['words'])))
    # Equal-sized exchange in E at x=22,y=17 (internal) and x=2,y=2 (background).
    # Words do not overlap either pixel, so ownership and scores remain unchanged.
    def exchange(r):
        p=inp['physical'][4]; w,h=p['size']; rooms=r['traces'][4]['rooms']; ext,inner=rooms
        x=trace_pixels(ext['room']['rects'],w,h); y=trace_pixels(inner['room']['rects'],w,h)
        assert x[2]&(1<<2) and y[17]&(1<<22)
        x,y=list(x),list(y); x[2]^=1<<2; y[2]^=1<<2; x[17]^=1<<22; y[17]^=1<<22
        for entry,z in zip(rooms,(x,y)):
            room=entry['room']; room['rects']=row_rects(z,w); ys=[j for j,v in enumerate(z) if v]
            room['box']=[min((z[j]&-z[j]).bit_length()-1 for j in ys),min(ys),max(z[j].bit_length() for j in ys),max(ys)+1]
            room['edge']=any((room['box'][0]==0,room['box'][1]==0,room['box'][2]==w,room['box'][3]==h)); room['rectangle']=False
        assert Counter((tuple(x),tuple(y)))!=separate(decode(p['mask']),w)
    add('same_area_wrong_component_pixels',exchange)
    for key,mutate in [('input_and_registry',lambda d:(d['physical'][1]['words'][0].__setitem__(0,'Банк'),d['registry'][2]['gold'][0].__setitem__(0,'БАНК'))),('missing_annotation',lambda d:d['registry'].pop()),('mask_and_hash',lambda d:d['physical'][0]['mask'][0].__setitem__(1,'0x1'))]:
        d=copy.deepcopy(inp); mutate(d)
        if key=='mask_and_hash':
            from check import sha
            d['physical'][0]['pixel_sha256']=sha(decode(d['physical'][0]['mask']),220)
        try: validate_registry(d); accepted=True
        except (AssertionError,ValueError): accepted=False
        attacks[key]=dict(accepted=accepted,expected_reject=True)
    return attacks

def main():
    ctl=geometry_control(); old=[127,65,65|28,65,127]; full=[127,65,127,65,127]
    def enumerate_gaps(rows):
        counts=Counter()
        for y,r in enumerate(rows):
            for x in range(7):
                if r>>x&1:
                    p=rows[:]; p[y]^=1<<x; counts[str(len(separate(p,7)))]+=1
        return dict(initial_components=len(separate(rows,7)),gap_counts=counts,total=sum(counts.values()))
    print(json.dumps(dict(independent_controls=ctl,attacks=attack_suite(),gap_old=enumerate_gaps(old),gap_closed=enumerate_gaps(full)),sort_keys=True,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
