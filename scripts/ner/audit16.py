"""Prepare prediction-free synthetic review batches and validate reviewer decisions."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'experiments/ner'
OUT = BASE / 'audit16'
SOURCES = {'v3':'v3-blind/blind.jsonl','c1':'c1-hard-address-v4/train.jsonl','lex':'lex51-data/train.jsonl'}
SIZE = {'v3': 252,'ru':150,'en':150,'lex':300}


def dump(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def prepare():
    OUT.mkdir(exist_ok=True)
    labels=set(re.findall(r'^\|[^|]*\(`([^`]+)`\)',(ROOT/'extracted/docs/classes.md').read_text(),re.MULTILINE))
    assert len(labels)==51
    pools=defaultdict(lambda:defaultdict(list))
    stats={}
    for src,file in SOURCES.items():
        raw=(BASE/file).read_bytes()
        counts=Counter()
        texts=set()
        shapes=set()
        for n,line in enumerate(raw.splitlines(),1):
            r=json.loads(line)
            name=r['language'] if src=='c1' else src
            t=r['text']
            marked=t
            end=len(t)
            for e in sorted(r['entities'],key=lambda x:-x['start']):
                a,b,k=e['start'],e['end'],e['type']
                if not 0<=a<b<=end or k not in labels or e.get('value',t[a:b])!=t[a:b]:
                    raise ValueError((src,n,a,b,k))
                counts['whitespace_edges']+=t[a:b].strip()!=t[a:b]
                counts['spans']+=1
                marked=marked[:a]+f'⟦{k}:{t[a:b]}⟧'+marked[b:]
                end=a
            shape=re.sub(r'⟦([^:]+):[^⟧]+⟧',r'<\1>',marked)
            shapes.add(' '.join(shape.casefold().split()))
            texts.add(' '.join(t.casefold().split()))
            counts['rows']+=1
            family=r.get('family_id',r.get('family'))
            pools[name][family].append([n,marked])
        stats[src]={'file':file,'sha256':hashlib.sha256(raw).hexdigest(),**counts,'unique':len(texts),'masked':len(shapes)}
    for name,size in SIZE.items():
        rng=random.Random('audit16:'+name)
        groups=pools[name]
        for bucket in groups.values():
            rng.shuffle(bucket)
        rows=[]
        while len(rows)<(756 if name=='v3' else 300):
            active=[g for g in groups.values() if g]
            if not active:
                raise ValueError(name)
            rng.shuffle(active)
            rows.extend(g.pop() for g in active)
        rows=sorted(rows[:756 if name=='v3' else 300])
        for i in range(0,len(rows),size):
            batch=f'{name}{1+i//size}'
            text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows[i:i+size])
            dest=OUT/f'{batch}.jsonl'
            if dest.exists() and dest.read_text()!=text:
                raise ValueError('Batch changed: '+batch)
            dest.write_text(text,encoding='utf8')
    dump(OUT/'manifest.json',stats)
    print(stats)


def summarize():
    records={}
    for name,size in SIZE.items():
        for i in range(1,1+(756 if name=='v3' else 300)//size):
            batch=f'{name}{i}'
            ids=[json.loads(line)[0] for line in (OUT/f'{batch}.jsonl').read_text().splitlines()]
            verdict=json.loads((OUT/f'{batch}.json').read_text())
            assert len(ids)==size==verdict['reviewed']
            for n in ids:
                assert (name,n) not in records
                records[name,n]={'batch':batch,'line':n,'luna':[],'sol':None}
            for issue in verdict['issues']:
                for n in issue['ids']:
                    # The first English reviewer used packet indices for STYLE only.
                    if batch=='en1' and issue['kind']=='STYLE' and n not in ids:
                        n=ids[n-1]
                    assert n in ids
                    records[name,n]['luna'].append(issue['kind'])
            for n in (ids if name=='en' else ids[:10]):
                records[name,n]['sol']=[]
    for (name,n),r in records.items():
        if name!='en' and r['luna']:
            r['sol']=[]
    assert len(records)==1656
    for lang in ('ru','en'):
        report=json.loads((OUT/f'sol-{lang}.json').read_text())
        subset={(r['batch'],n):r for (k,n),r in records.items() if (k=='en')==(lang=='en') and r['sol'] is not None}
        assert len(subset)==report['reviewed']
        for issue in report['issues']:
            for n in issue['ids']:
                r=records['en',n] if lang=='en' else subset[issue['batch'],n]
                r['sol'].append(issue['kind'])
    dump(OUT/'registry.json',list(records.values()))
    print('Luna',len(records),'Sol',sum(r['sol'] is not None for r in records.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize',action='store_true')
    summarize() if parser.parse_args().summarize else prepare()
