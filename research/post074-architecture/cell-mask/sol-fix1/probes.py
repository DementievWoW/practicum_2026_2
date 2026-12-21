"""Independent content probes for the frozen input and addressed audit."""
import copy,json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent
N=H.parent
sys.path.insert(0,str(N/'luna-fix1'))
import audit as A
sys.path.insert(0,str(N/'sol'))
import check as C

D=A.load('inputs.json'); R=A.load('results.json')
def row_rects(z,w):
    return [[m.start(),y,m.end(),y+1] for y,row in enumerate(z) for m in re.finditer('1+',format(row,f'0{w}b')[::-1])]
def swap_pixels(d,r):
    w,h=d['physical'][4]['size']; rooms=r['traces'][4]['rooms']; ext,inner=rooms
    x=list(C.trace_pixels(ext['room']['rects'],w,h)); y=list(C.trace_pixels(inner['room']['rects'],w,h))
    x[2]^=1<<2; y[2]^=1<<2; x[17]^=1<<22; y[17]^=1<<22
    for e,z in zip(rooms,(x,y)):
        room=e['room']; room['rects']=row_rects(z,w); ys=[j for j,v in enumerate(z) if v]
        room['box']=[min((z[j]&-z[j]).bit_length()-1 for j in ys),min(ys),max(z[j].bit_length() for j in ys),max(ys)+1]
        room['edge']=any((room['box'][0]==0,room['box'][1]==0,room['box'][2]==w,room['box'][3]==h)); room['rectangle']=False

def reorder_rooms(d,r):
    # Renumber both room records and word-region references after valid component reordering.
    t=r['traces'][8]; rooms=t['rooms']; n=len(rooms); rooms.reverse()
    for i,rec in enumerate(rooms): rec['id']=i
    for rec in t['word_regions']:
        rec['regions']=[[n-1-i,a,k] for i,a,k in rec['regions']]; rec['regions'].sort()
        if rec['full_region'] is not None: rec['full_region']=n-1-rec['full_region']

def reorder_metrics(d,r):
    for rec in r['metrics']:
        for v in rec['methods'].values():
            for k in ('predictions','false','missed','unassigned_hits'): v[k].reverse()
            for b in ('base','component'):
                for k in ('gain','loss','new_fp','gone_fp'): v[b][k].reverse()

def coupled_metric(d,r):
    # Make the saved result and before snapshot's methods agree in the harness, yet the
    # semantic metrics are invalid. This checks that the content verifier is independent.
    rec=r['metrics'][8]; rec['methods']['mask']['tp']+=1

def main():
    cases={}
    def test(name,fn,good=False,mirror=False,diagnostic=False):
        d,r=copy.deepcopy(D),copy.deepcopy(R); fn(d,r)
        orig=A.load
        if mirror:
            def load(path):
                v=orig(path)
                if path=='before/results.json':
                    for old,new in zip(v['metrics'],r['metrics']): old['methods']=copy.deepcopy(new['methods'])
                return v
            A.load=load
        try:
            try: A.verify(d,r); got=True
            except (AssertionError,ValueError,TypeError,IndexError,KeyError,StopIteration): got=False
        finally: A.load=orig
        cases[name]=dict(accepted=got,expected=good,mirror=mirror,diagnostic=diagnostic)
    test('positive_original',lambda d,r:None,True)
    test('positive_transform_and_rect_order',lambda d,r:(r['transforms'].reverse(),r['traces'][4]['rooms'][0]['room']['rects'].reverse()),True)
    test('positive_room_renumbering',reorder_rooms,True)
    test('positive_metric_multiset_order',reorder_metrics,True)
    test('positive_metric_order_mirror',reorder_metrics,True,True)
    test('prior_equal_area_pixels',swap_pixels)
    test('prior_false_bad',lambda d,r:r['traces'][1]['rooms'][1]['bad'].append(copy.deepcopy(r['traces'][1]['rooms'][1]['words'][0])))
    test('prior_false_conflicts',lambda d,r:r['traces'][1]['rooms'][1]['conflicts'].append(copy.deepcopy(r['traces'][1]['rooms'][1]['words'])))
    test('prior_duplicate_transform',lambda d,r:r['transforms'].__setitem__(1,copy.deepcopy(r['transforms'][0])))
    test('prior_missing_method',lambda d,r:r['transforms'][4]['physical'].pop('mask'))
    test('wrong_room_id',lambda d,r:r['traces'][8]['rooms'][0].__setitem__('id',42))
    test('wrong_normalized_regions',lambda d,r:r['transforms'][0].__setitem__('normalized_regions',0))
    test('wrong_physical_size',lambda d,r:r['transforms'][3]['size'].__setitem__(0,r['transforms'][3]['size'][0]+1))
    test('wrong_reverse_word_box',lambda d,r:r['transforms'][3]['words'][0][1].__setitem__(0,r['transforms'][3]['words'][0][1][0]+1))
    test('duplicate_physical_triple',lambda d,r:r['transforms'][4]['physical']['mask'].append(copy.deepcopy(r['transforms'][4]['physical']['mask'][0])))
    test('missing_physical_triple',lambda d,r:r['transforms'][4]['physical']['mask'].pop())
    test('missing_physical_free_region',lambda d,r:r['transforms'][4]['rooms'].pop())
    test('duplicated_word_membership',lambda d,r:r['transforms'][4]['word_regions'].append(copy.deepcopy(r['transforms'][4]['word_regions'][0])))
    test('wrong_owner_with_regions',lambda d,r:(r['traces'][8]['word_regions'][0].__setitem__('full_region',999),r['traces'][8]['word_regions'][0]['regions'][0].__setitem__(0,999)))
    test('wrong_metric_with_snapshot_mirror',coupled_metric,False,True)
    test('wrong_metric_multiplicity_with_snapshot_mirror',lambda d,r:r['metrics'][13]['methods']['mask']['predictions'].append(copy.deepcopy(r['metrics'][13]['methods']['mask']['predictions'][0])),False,True)
    test('diagnostic_comparisons_mutated',lambda d,r:r['transforms'][0]['operations'].__setitem__('comparisons',-1),False,False,True)
    print(json.dumps(cases,ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__':main()
