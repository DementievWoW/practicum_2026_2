"""Aggregate exact per-record counters without cancelling FP or TP changes."""
import json
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent
def aggregate(rows):
    out={}
    for m in ('base','graph','layout_join','raw_forced','merged_forced','hybrid','supported'):
        vals=[r['methods'][m] for r in rows]
        result={k:sum(v[k] for v in vals) for k in ('tp','fp','fn','empty')}
        result.update({k:sum(sum(n for _,n in v[k]) for v in vals) for k in ('new_fp','gone_fp','gained','lost')})
        result['unassigned']=dict(Counter(e['kind'] for v in vals for e in v['unassigned']))
        out[m]=result
    return out

def main():
    d=json.loads((H/'results.json').read_text()); inp=json.loads((H/'inputs.json').read_text())
    rows=d['metrics']
    groups={}
    for r in rows:
        case=r['case']
        group='chain.'+case.split('.')[2]+'.'+case.split('.')[3][0] if case.startswith('chain.') else case.split('.')[2][0]
        groups.setdefault(group,[]).append(r)
    chains=[]
    for i,p in enumerate(d['traces']):
        if len(p['groups'])==1 and inp['physical'][i]['size'][1]==180:
            g=p['groups'][0]['raw']; n=len(g['labels']); m=len(g['values'])
            assert g['weight']==60*m and len(g['forced'])==(n if n==m else 0)
            chains.append(dict(input=i,labels=n,values=m,weight=g['weight']/g['scale'],
                               forced=len(g['forced']),components=[(len(c['left']),len(c['right'])) for c in g['components']]))
    ops={}
    for t in d['traces']:
        for g in t['groups']:
            for name in ('raw','joined'):
                x=g[name]
                for c in x['components']:
                    size=f"{len(c['left'])}x{len(c['right'])}"
                    o=ops.setdefault(size,dict(components=0,scans=0,removal_solves=0))
                    o['components']+=1
                    o['scans']+=c['detail']['scans']
                    o['removal_solves']+=len(c['detail']['removals'])
    old=json.loads((H/'replay.json').read_text())
    oldsum={m:{k:sum(r['metrics'][m][k] for r in old['records']) for k in ('tp','fp','fn')}
            for m in ('base','graph','layout_join','raw_forced','merged_forced','hybrid','supported')}
    miss=old['prior_common_misses']
    out=dict(all=aggregate(rows),groups={k:aggregate(v) for k,v in sorted(groups.items())},
             chains=chains,operations=ops,previous=oldsum,previous_common=dict(total=sum(x['count'] for x in miss),
             recovered=sum(x['recovered'] for x in miss)))
    print(json.dumps(out,ensure_ascii=False,sort_keys=True,separators=(',',':')))
if __name__=='__main__': main()
