"""Pre-experiment logical reference using owner subsets, no author imports.

All fragment words in the prescribed small matrix are independently chosen
so their ordered combination is valid for both classes. Geometry and actual
word validity are separately checked against physical inputs after execution.
"""
from collections import Counter
from itertools import chain, combinations, product
import json

ROLES = (None, 'VAL', 'CONT', 'NOTE')
CODES = (None, 'R1', 'R2', 'R9')

def subsets(seq):
    return chain.from_iterable(combinations(seq, length) for length in range(len(seq)+1))

def owner_reference(owner_codes, fragments):
    """Independent product of physical-owner subsets, each locally consistent."""
    choices = []
    for code in owner_codes:
        eligible = [i for i,(r,c) in enumerate(fragments) if r != 'NOTE' and c in (None, code)]
        choices.append([indices for indices in subsets(eligible)
                        if not indices or (fragments[indices[0]][0] != 'CONT'
                                           and all(fragments[i][0] != 'VAL' for i in indices[1:]))])
    answers = set()
    mandatory_non_notes = {i for i,(r,c) in enumerate(fragments) if r in ('VAL','CONT')}
    for blocks in product(*choices):
        occupied = set().union(*map(set,blocks))
        if len(occupied) != sum(map(len,blocks)) or not mandatory_non_notes <= occupied:
            continue
        v = [0]*len(fragments)
        for owner,indices in enumerate(blocks,1):
            for i in indices:
                v[i] = owner
        answers.add(tuple(v))
    return sorted(answers)

def summarize(worlds, nowner):
    per_world_links = [set((o, tuple(i for i,v in enumerate(w) if v==o))
                           for o in range(1,nowner+1) if o in w) for w in worlds]
    per_world_parts = [{(v,i) for i,v in enumerate(w) if v>0} for w in worlds]
    def intersect(sets):
        return sorted(set.intersection(*sets)) if sets else []
    def union(sets):
        return sorted(set().union(*sets))
    return dict(worlds=worlds, required_links=intersect(per_world_links),
                available_links=union(per_world_links), required_fragments=intersect(per_world_parts),
                available_fragments=union(per_world_parts), gold_link_occurrences=sum(map(len,per_world_links)),
                gold_part_occurrences=sum(map(len,per_world_parts)))

MAIN = dict(A=(['R1'],[('VAL','R1')]), B=(['R1'],[('NOTE','R1')]),
            C=(['R1'],[(None,'R1')]), D=(['R1'],[('VAL','R1'),('CONT','R1')]),
            E=(['R1'],[('VAL','R1'),('NOTE','R1')]), F=(['R1'],[('VAL','R1'),(None,'R1')]),
            G=(['R1','R2'],[('VAL','R1')]), H=(['R1','R2'],[('VAL',None)]),
            I=(['R1','R1'],[('VAL','R1')]), J=(['R1','R2'],[('VAL','R2'),('VAL','R1')]),
            K=(['R1'],[('CONT','R1')]), L=(['R1'],[('VAL','R1')]))

def main():
    main_exp = {name:summarize(owner_reference(codes,rows),len(codes)) for name,(codes,rows) in MAIN.items()}
    small = []
    for f1,f2 in product(product(ROLES,CODES),repeat=2):
        f=[f1,f2]
        # Cross-check owner-subset construction with a second full-vector predicate.
        via_vector = []
        for v in product(range(3),repeat=2):
            if any((o==0 and r in ('VAL','CONT')) or (o>0 and (r=='NOTE' or c not in (None,f'R{o}'))) for o,(r,c) in zip(v,f)):
                continue
            if any(o>0 and ((r=='VAL' and o in v[:i]) or (r=='CONT' and o not in v[:i])) for i,(o,(r,c)) in enumerate(zip(v,f))):
                continue
            via_vector.append(v)
        exp=summarize(owner_reference(('R1','R2'),f),2)
        assert exp['worlds']==via_vector
        small.append(dict(fragments=f,**exp))
    hist=Counter(len(e['worlds']) for e in small)
    totals={'physical':4*len(MAIN), 'annotation':4*sum(max(len(e['worlds']),1) for e in main_exp.values()),
            'worlds':4*sum(len(e['worlds']) for e in main_exp.values()),
            'gold':4*sum(e['gold_link_occurrences'] for e in main_exp.values()),
            'required_tp':4*sum(len(e['worlds'])*len(e['required_links']) for e in main_exp.values()),
            'gold_fragments':4*sum(e['gold_part_occurrences'] for e in main_exp.values()),
            'required_fragments_by_annotation':4*sum(len(e['worlds'])*len(e['required_fragments']) for e in main_exp.values()),
            'required_fragments_by_observation':4*sum(len(e['required_fragments']) for e in main_exp.values())}
    assert tuple(totals.values())==(48,64,60,56,28,64,40,36)
    assert len(small)==256 and sum(hist.values())==256
    print(json.dumps(dict(main=main_exp,main_totals=totals,small=small,small_totals=dict(
        physical=len(small),pre_filter_vectors=len(small)*9,histogram=dict(sorted(hist.items())),
        compatible_worlds=sum(len(e['worlds']) for e in small),
        compulsory_fragments=sum(len(e['required_fragments']) for e in small),
        compulsory_links=sum(len(e['required_links']) for e in small))),ensure_ascii=False,sort_keys=True,indent=2))

if __name__ == '__main__':
    main()
