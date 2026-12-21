"""Static summaries and explicit acceptance predicates for the frozen run."""
import json,re
from pathlib import Path
from collections import Counter
from raster import decode
from evaluate import key
H=Path(__file__).resolve().parent
def read(n): return json.loads((H/n).read_text())
def main():
    d=read('inputs.json'); r=read('results.json'); records=r['metrics']
    names=list(records[0]['methods']); names.sort()
    assert len(records)==78 and len(r['traces'])==48
    def totals(rows):
        out={}
        for m in names:
            vals=[x['methods'][m] for x in rows]
            a={k:sum(v[k] for v in vals) for k in ('tp','fp','fn','empty')}
            for base in ('base','component'):
                a[base]={k:sum(sum(e[-1] for e in v[base][k]) for v in vals)
                         for k in ('gain','loss','new_fp','gone_fp')}
            a['unassigned_full']=a['unassigned_partial']=0
            for v in vals:
                for l,b,word,area in v['unassigned_hits']:
                    full=(word[2]-word[0])*(word[3]-word[1])
                    a['unassigned_full' if area==full else 'unassigned_partial']+=1
            out[m]=a
        return out
    strata={}
    for axis,selector in [('case',lambda x:x['case'].split('.')[2][0]),
                          ('language',lambda x:x['case'].split('.')[0]),
                          ('columns',lambda x:x['case'].split('.')[1])]:
        for v in sorted({selector(x) for x in records}):
            strata[axis+'.'+v]=totals([x for x in records if selector(x)==v])
    split={part:{m:Counter(tp=0,fp=0,fn=0) for m in names} for part in ('target','neighbors')}
    for rr,reg in zip(records,d['registry']):
        n=int(reg['case'].split('.')[1]); target=32+180*(n//2)
        gold=Counter(map(key,reg['gold']))
        for m in names:
            pred=Counter({(k,tuple(l),tuple(v)):count for k,l,v,count in rr['methods'][m]['predictions']})
            for part in split:
                select=lambda c:Counter({k:v for k,v in c.items() if (k[1][0]==target)==(part=='target')})
                g,p=select(gold),select(pred)
                split[part][m].update(tp=sum((p&g).values()),fp=sum((p-g).values()),fn=sum((g-p).values()))
    # Check same coordinate observations and exact one-pixel differences.
    pairs=[]
    for li in range(2):
      for ni,n in enumerate((1,5,7)):
        pages=d['physical'][li*24+ni*8:li*24+ni*8+8]
        for group in ('ABEG','CDF'):
            ids=['ABCDEFGH'.index(c) for c in group]
            assert all(pages[i]['words']==pages[ids[0]]['words'] and pages[i]['size']==pages[ids[0]]['size'] for i in ids)
            for m in ('base','component'):
                ix=li*24+ni*8
                preds=[next(x for x in records if x['input']==ix+i)['methods'][m]['predictions'] for i in ids]
                assert all(x==preds[0] for x in preds)
        for a,b in [('A','E'),('D','F')]:
            ra=decode(pages['ABCDEFGH'.index(a)]['mask'],40+180*n,144)
            rb=decode(pages['ABCDEFGH'.index(b)]['mask'],40+180*n,144)
            delta=sum((x^y).bit_count() for x,y in zip(ra,rb))
            assert delta==1
            pairs.append([li,n,a,b,delta])
    reasons=Counter(t['reason'] or 'selected' for tr in r['traces'] for t in tr['rooms'])
    ops=Counter()
    for tr in r['traces']: ops.update(tr['operations'])
    geom_pass=all(x['methods']['mask']['fp']==x['methods']['mask']['fn']==0
                  for x in records if x['case'].split('.')[2][0] in 'ACD')
    assert geom_pass and len(r['transforms'])==64 and len(r['replay'])==110
    admission={}
    for m in ('mask_hybrid','common_hybrid'):
        groups={}
        for case in 'ABCDEFGH':
            rows=[x for x in records if x['case'].split('.')[2][0]==case]
            t=totals(rows)[m]['base']
            groups[case]={k:t[k] for k in ('gain','loss','new_fp','gone_fp')}
        admission[m]=dict(groups=groups,passed=all(not g['loss'] and not g['new_fp'] for g in groups.values()))
    return dict(total=totals(records),strata=strata,ownership_split=split,
                geometry_hypothesis_5_05=geom_pass,automatic_5_06=admission,
                coordinate_pairs_checked=12,one_pixel_differences=pairs,
                room_reasons=reasons,operations=ops,transforms=64,replay=110)
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
