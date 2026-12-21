"""Content-only adversarial probes; no manifest or stored-result equality in the audit."""
import copy,json,re
from collections import Counter
import audit as A

def row_rects(z,w):
    return [[m.start(),y,m.end(),y+1] for y,row in enumerate(z)
            for m in re.finditer('1+',format(row,f'0{w}b')[::-1])]

def main():
    d=A.load('inputs.json'); r=A.load('results.json'); results={}
    def test(name,mutate,good=False):
        dd=copy.deepcopy(d); rr=copy.deepcopy(r); mutate(dd,rr)
        try: A.verify(dd,rr); accepted=True
        except (AssertionError,ValueError,TypeError,IndexError,KeyError,StopIteration): accepted=False
        assert accepted==good,(name,accepted,good)
        results[name]=dict(accepted=accepted,expected=good)
    def exchange(d,r):
        w,h=d['physical'][4]['size']; rooms=r['traces'][4]['rooms']; ext,inner=rooms
        x=list(A.trace_pixels(ext['room']['rects'],w,h)); y=list(A.trace_pixels(inner['room']['rects'],w,h))
        assert x[2]&(1<<2) and y[17]&(1<<22)
        x[2]^=1<<2; y[2]^=1<<2; x[17]^=1<<22; y[17]^=1<<22
        for e,z in zip(rooms,(x,y)):
            room=e['room']; room['rects']=row_rects(z,w); ys=[j for j,v in enumerate(z) if v]
            room['box']=[min((z[j]&-z[j]).bit_length()-1 for j in ys),min(ys),max(z[j].bit_length() for j in ys),max(ys)+1]
            room['edge']=any((room['box'][0]==0,room['box'][1]==0,room['box'][2]==w,room['box'][3]==h))
            room['rectangle']=False
    test('positive_original',lambda d,r:None,True)
    test('positive_rect_and_method_permutation',
         lambda d,r:(r['traces'][4]['rooms'][0]['room']['rects'].reverse(),
                     r['transforms'][0].__setitem__('physical',dict(reversed(list(r['transforms'][0]['physical'].items()))))),True)
    test('same_area_disconnected_pixels',exchange)
    test('false_bad_trace',lambda d,r:r['traces'][1]['rooms'][1]['bad'].append(copy.deepcopy(r['traces'][1]['rooms'][1]['words'][0])))
    test('false_conflicts_trace',lambda d,r:r['traces'][1]['rooms'][1]['conflicts'].append(copy.deepcopy(r['traces'][1]['rooms'][1]['words'])))
    test('duplicate_transform',lambda d,r:r['transforms'].__setitem__(1,copy.deepcopy(r['transforms'][0])))
    test('missing_transform_method',lambda d,r:r['transforms'][4]['physical'].pop('mask'))
    test('missing_region',lambda d,r:r['traces'][0]['rooms'].pop())
    test('duplicate_region',lambda d,r:r['traces'][0]['rooms'].append(copy.deepcopy(r['traces'][0]['rooms'][-1])))
    test('wrong_region_bbox',lambda d,r:r['traces'][0]['rooms'][0]['room']['box'].__setitem__(1,1))
    test('wrong_word_owner',lambda d,r:r['traces'][0]['word_regions'][0].__setitem__('full_region',999))
    test('wrong_selected',lambda d,r:r['traces'][1]['rooms'][1]['selected'].__setitem__(0,'БАНК'))
    test('wrong_fragment',lambda d,r:r['traces'][1]['rooms'][1]['fragments'][0][1].__setitem__(0,33))
    test('unowned_removed',lambda d,r:r['metrics'][0]['unowned_registry'].clear())
    test('wrong_metric',lambda d,r:r['metrics'][1]['methods']['mask'].__setitem__('tp',99))
    test('wrong_physical_box',lambda d,r:r['transforms'][4]['physical']['mask'][0][1].__setitem__(0,999))
    test('missing_annotation',lambda d,r:d['registry'].pop())
    test('wrong_rle_count',lambda d,r:r['transforms'][0]['mask'][0].__setitem__(0,-1))
    test('wrong_room_id',lambda d,r:r['traces'][1]['rooms'][1].__setitem__('id',0))
    test('wrong_reason',lambda d,r:r['traces'][1]['rooms'][1].__setitem__('reason','boundary'))
    test('wrong_labels',lambda d,r:r['traces'][1]['rooms'][1]['labels'].clear())
    test('wrong_words',lambda d,r:r['traces'][1]['rooms'][1]['words'].clear())
    test('wrong_merge_conflict_count',lambda d,r:r['traces'][1]['conflicts'].__setitem__(0,99))
    test('wrong_normalized_count',lambda d,r:r['transforms'][0].__setitem__('normalized_regions',999))
    test('missing_replay',lambda d,r:r['replay'].pop())
    test('coupled_word_and_gold',lambda d,r:(d['physical'][1]['words'][0].__setitem__(0,'Банк'),d['registry'][2]['gold'][0].__setitem__(0,'БАНК')))
    def maskhash(d,r):
        p=d['physical'][0]; p['mask'][0][1]='0x1'; p['pixel_sha256']=A.sha(A.decode(p['mask']),p['size'][0])
    test('coupled_mask_hash',maskhash)
    return results
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
