"""Recalculate recorded connection multisets and physical frames from source records."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def connection(t):
    return t[0], tuple(t[1]), tuple(t[2])


def unpack(items):
    pairs = [(connection(t), n) for t, n in items]
    assert len({k for k, _ in pairs}) == len(pairs)
    assert all(isinstance(n, int) and n > 0 for _, n in pairs)
    return Counter(dict(pairs))


def summary_row(record, truth, base):
    p = unpack(record['predictions'])
    correct = p & truth
    errors = p - truth
    missing = truth - p
    changes = {'fp_list': errors, 'fn_list': missing,
               'new_fp': errors - (base - truth),
               'gone_fp': (base - truth) - errors,
               'gained': correct - (base & truth),
               'lost': (base & truth) - correct}
    for key, c in changes.items():
        assert unpack(record[key]) == c
    counts = Counter(tp=correct.total(), fp=errors.total(), fn=missing.total())
    assert all(record[k] == counts[k] for k in ('tp','fp','fn'))
    counts.update({k: changes[k].total() for k in ('new_fp', 'gone_fp', 'gained', 'lost')})
    return counts, p


def intersection(a, b):
    return max(0, min(a[2],b[2]) - max(a[0],b[0])) * max(0, min(a[3],b[3]) - max(a[1],b[1]))


def unassigned(p, gold, physical, record):
    labels = {tuple(b) for b in gold['empty']}
    owned = labels | {tuple(b) for _, lb, _, fragments in gold['gold'] for b in [lb, *fragments]}
    extraneous = [tuple(b) for _, b in physical['words'] if tuple(b) not in owned]
    expected = Counter()
    for (_, label, value), count in p.items():
        for b in extraneous:
            area = intersection(value,b)
            if area:
                kind = 'full' if area == (b[2]-b[0])*(b[3]-b[1]) else 'partial'
                expected[label, value, b, kind, area] += count
    got = Counter((tuple(e['label']), tuple(e['value']), tuple(e['unassigned']), e['kind'], e['area']) for e in record['unassigned'])
    assert expected == got
    assert record['empty'] == sum(count for (_, l, _),count in p.items() if l in labels)
    return Counter(empty=record['empty'], full=sum(n for k,n in expected.items() if k[3]=='full'), partial=sum(n for k,n in expected.items() if k[3]=='partial'))


def rotate(b, size, angle):
    x,y,r,t=b
    w,h=size
    return {0:(x,y,r,t), 90:(h-t,x,h-y,r), 180:(w-r,h-t,w-x,h-y), 270:(y,w-r,t,w-x)}[angle % 360]


def main(directory):
    data=load(directory/'inputs.json')
    results=load(directory/'results.json')
    reg=load(directory/'replay.json')
    main_totals=defaultdict(Counter)
    groups=defaultdict(lambda: defaultdict(Counter))
    predictions=defaultdict(dict)
    docs=data['physical']
    registry={(r['input'],r['case']):r for r in data['registry']}
    assert len(registry)==len(results['metrics'])==152 and len(docs)==112
    assert len({(tuple(d['size']),tuple(sorted((word,tuple(b)) for word,b in d['words']))) for d in docs})==112
    assert sum(len(r['gold']) for r in registry.values())==1660
    seen=set()
    for row in results['metrics']:
        ident=row['input'],row['case']
        assert ident not in seen; seen.add(ident)
        truth_record=registry[ident]
        truth=Counter(connection(t) for t in truth_record['gold'])
        base=unpack(row['methods']['base']['predictions'])
        group='chain' if ident[1].startswith('chain.') else ident[1].split('.')[2][0]
        for method,r in row['methods'].items():
            counts,p=summary_row(r,truth,base)
            if method in predictions[ident[0]]:
                assert predictions[ident[0]][method]==p
            predictions[ident[0]][method]=p
            counts.update(unassigned(p,truth_record,docs[ident[0]],r))
            main_totals[method].update(counts)
            groups[group][method].update(counts)
    assert seen==set(registry)
    prior=ROOT.parent/'geometry-recheck'/'luna'
    old=load(prior/'inputs.json'); old_metrics=load(prior/'metrics.json')
    source={f'single.{i}':s['probe'] for i,s in enumerate(old['singles'])}
    source.update({f'pair.{i}.{j}':p for i,s in enumerate(old['pairs']) for j,p in enumerate(s['states'])})
    old_totals=defaultdict(Counter)
    reg_groups=defaultdict(lambda: defaultdict(Counter))
    seen=set()
    records={}
    for row in reg['records']:
        tag=row['tag']; assert tag not in seen; seen.add(tag); records[tag]=row
        doc=source[tag]; truth=Counter(connection(t) for t in doc['gold'])
        base=unpack(row['metrics']['base']['predictions'])
        for method,r in row['metrics'].items():
            counts,p=summary_row(r,truth,base)
            rotated=Counter({(k,rotate(l,doc['size'],doc['angle']),rotate(v,doc['size'],doc['angle'])):n for (k,l,v),n in p.items()})
            assert Counter(connection(t) for t in row['physical'][method])==rotated
            old_totals[method].update(counts)
            reg_groups[tag.split('.')[0]][method].update(counts)
    assert seen==set(source) and len(source)==110
    common_misses=Counter()
    recovered=Counter()
    for i,rec in enumerate(old['singles']):
        if rec['factor']!='columns': continue
        methods=old_metrics['singles'][i].values()
        misses=[unpack(r['fn_list']) for r in methods]
        shared=misses[0]
        for miss in misses[1:]: shared=shared & miss
        p=unpack(records[f'single.{i}']['metrics']['hybrid']['predictions'])
        common_misses.update({(i,t):n for t,n in shared.items()})
        recovered.update({(i,t):n for t,n in (shared & p).items()})
    saved={(r['page'],connection(r['triple'])):r for r in reg['prior_common_misses']}
    assert len(saved)==len(reg['prior_common_misses'])
    assert Counter({k:r['count'] for k,r in saved.items()})==common_misses
    assert Counter({k:r['recovered'] for k,r in saved.items() if r['recovered']})==recovered
    return dict(observations=len(docs), annotations=len(registry), links=1660, main=main_totals, groups=groups,
                old_observations=len(source), old=old_totals, old_groups=reg_groups,
                earlier_common={'total':common_misses.total(),'recovered':recovered.total()})


if __name__=='__main__':
    print(json.dumps(main(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'luna')),ensure_ascii=False,sort_keys=True,indent=2))
