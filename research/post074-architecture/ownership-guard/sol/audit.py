"""Independent audit of frozen guard study; only synthetic local coordinates."""
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

G = Path(__file__).resolve().parents[1]
A = G.parent
C = A / "ownership-cycle/luna"
L = G / "luna"
sys.path[:0] = [str(L), str(C), str(A)]
from guard import evaluate, causes
from source import columns
from layout_families import local, joined
from ownership import Page, measure

def read(path):
    return json.loads(path.read_text())

def link(record):
    return record[0], tuple(record[1]), tuple(record[2])

def subtract(a,b):
    remaining = list(a)
    for x in b:
        if x in remaining:
            remaining.remove(x)
    return remaining

def intersect(a,b):
    return subtract(a,subtract(a,b))

def observation(words):
    ordered = sorted(words, key=lambda w: (w[1][1],w[1][0],w[0]))
    text = "\n".join(s for s,_ in ordered)
    coords = []
    for i,(s,(x,y,r,b)) in enumerate(ordered):
        if i:
            coords.append(None)
        edges = [x+(j*(r-x))//len(s) for j in range(len(s)+1)]
        coords.extend((edges[j],y,edges[j+1],b) if char!=" " else None
                      for j,char in enumerate(s))
    return text,coords

def digest(obs):
    return hashlib.sha256(json.dumps(obs,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def hit(a,b):
    return all(max(a[i],b[i]) < min(a[i+2],b[i+2]) for i in [0,1])

def conflicts(a,b):
    return any(hit(x,y) for x in a[1:] for y in b[1:])

def baseline(text,coords):
    b = columns.parts(text,coords)
    a,c = local(text,coords),joined(text,coords)
    shared = sorted(set(a).intersection(c))
    free = [x for x in shared if x not in b and not hit(*x[1:])
            and all(not conflicts(x,y) for y in b)]
    kept = [x for x in free if not any(x!=y and conflicts(x,y) for y in free)]
    return dict({'46a':b,'local':a,'joined':c,'intersection':shared,'base_shared':b+kept})

def score(gold,base,output,empty):
    tp,fp = intersect(output,gold),subtract(output,gold)
    bt,bf = intersect(base,gold),subtract(base,gold)
    return dict(tp=len(tp),fp=len(fp),fn=len(subtract(gold,output)),
                gain_tp=len(subtract(tp,bt)),lost_tp=len(subtract(bt,tp)),
                new_fp=len(subtract(fp,bf)),removed_fp=len(subtract(bf,fp)),
                empty_fp=sum(x[1] in empty for x in fp))

def scores(gold,outputs,empty):
    return {k:score(gold,outputs["46a"],v,empty) for k,v in outputs.items()}

def compare_variants(text,coords,gold,empty):
    actual,variants,reasons = evaluate(text,coords)
    assert actual==baseline(text,coords)
    base=actual["46a"]
    assert [p for p,rs in reasons]==actual["base_shared"][len(base):]
    for name in variants:
        keep=[p for p,rs in reasons if not set(rs)-({name[-1]} if name.startswith("without_") else set())]
        assert variants[name]==base+keep
        assert all(not conflicts(a,b) for i,a in enumerate(keep) for b in base+keep[:i])
        assert all(not hit(*p[1:]) for p in keep)
    out={**actual,**variants}
    return out,reasons,scores(gold,out,empty)

def transform(p,scale,x,y):
    if p is None: return None
    return tuple(n*scale+(x if i%2==0 else y) for i,n in enumerate(p))

def maplink(p,*args):
    return p[0],transform(p[1],*args),transform(p[2],*args)

def verify_invariance(text,coords,out,reasons,settings):
    for settings_row in settings:
        moved=[transform(p,*settings_row) for p in coords]
        a,b,why=evaluate(text,moved)
        assert all([maplink(p,*settings_row) for p in answers]==(a|b)[name]
                   for name,answers in out.items())
        assert [(maplink(p,*settings_row),rs) for p,rs in reasons]==why

def fresh():
    # Deliberately new coordinates, labels, and fiction; no reuse of golden examples.
    cases=[]
    def add(key,items,truth,empty=()):
        words=[(s,(x,y,x+8*len(s),y+20)) for s,x,y in items]
        gold=[(k,words[l][1],words[v][1] if isinstance(v,int) else
               (min(words[i][1][0] for i in v), min(words[i][1][1] for i in v),
                max(words[i][1][2] for i in v), max(words[i][1][3] for i in v))) for k,l,v in truth]
        empties=[words[i][1] for i in empty]
        t,b=observation(words)
        out,rs,stats=compare_variants(t,b,gold,empties)
        verify_invariance(t,b,out,rs,[(1,19,17),(3,47,63)])
        cases.append(dict(key=key,words=words,text=t,boxes=b,gold=gold,empty=empties,
                          outputs=out,reasons=rs,stats=stats))
    positive=[("Country",101,80),("Merovia",370,80),("Bank",760,80),("Rilfund",1020,80)]
    add("opposite_filled",positive,[("СТРАНА",0,1),("БАНК",2,3)])
    add("opposite_empty_note",positive,[("БАНК",2,3)],[0])
    for gap in (40,41,52):
        items=positive+[("Dovera",380,80+gap)]
        add(f"tail_{gap}_wrap",items,[("СТРАНА",0,[1,4]),("БАНК",2,3)])
        add(f"tail_{gap}_note",items,[("СТРАНА",0,1),("БАНК",2,3)])
    for text,real in [("NOT PROVIDED",False),("not available",False),("not disclosed",False),("None Such Bank",True)]:
        items=[("Bank",101,80),(text,370,80),("City",760,80),("Norelia",1020,80)]
        truth=[("ГОРОД",2,3)]+([("БАНК",0,1)] if real else [])
        add("refusal/"+text,items,truth,[] if real else [0])
    for i,j in [(0,1),(2,3),(4,5),(6,7)]:
        assert cases[i]["text"]==cases[j]["text"] and cases[i]["boxes"]==cases[j]["boxes"]
        assert cases[i]["outputs"]==cases[j]["outputs"] and cases[i]["gold"]!=cases[j]["gold"]
    return cases

def optimal_bounds(classes):
    counts=Counter()
    exceptions=[]
    for pages in classes.values():
        group,first=pages[0]
        b=list(map(link,first["outputs"]["46a"]))
        shared=list(map(link,first["outputs"]["base_shared"]))
        extra=subtract(shared,b)
        truths=[list(map(link,p["gold"])) for _,p in pages]
        remain=[subtract(g,b) for g in truths]
        common=remain[0]
        for others in remain[1:]:
            common=intersect(common,others)
        free=[p for p in common if not any(conflicts(p,q) for q in b)]
        # Brute force all actual additive choices independently; objective exact TP sum
        # subject to preserving baseline and adding zero FP in every annotation.
        best=0
        for n in range(len(extra)+1):
            for subset in itertools.combinations(extra,n):
                if all(not subtract(subset,r) for r in remain):
                    if all(not conflicts(p,q) for i,p in enumerate(subset) for q in subset[:i]):
                        best=max(best,n*len(pages))
        count=len(pages)
        counts.update(dict(observations=1,annotations=count,gold=sum(map(len,truths)),
                           base_tp=sum(len(intersect(b,g)) for g in truths),
                           base_fp=sum(len(subtract(b,g)) for g in truths),
                           common_remaining=count*len(common),free_remaining=count*len(free),
                           possible_in_pool=best))
        permitted=intersect(free,extra)
        assert best==len(permitted)*count
        if permitted!=common and (subtract(common,permitted) or subtract(permitted,common)):
            exceptions.append(dict(group=group,key=first["key"],
                                   occupied_by_base=sorted(subtract(common,free)),
                                   absent_from_pool=sorted(subtract(free,permitted))))
    return dict(counts=counts,exceptions=sorted(exceptions,key=lambda x:(x["group"],x["key"])))

def main():
    frozen=read(C/"results.json")
    expected=read(L/"results.json")
    saved={(r["group"],r["key"]):r for r in expected["rows"]}
    assert len(saved)==len(expected["rows"])==229
    groups,prices,causes_by_group={}, {}, {}
    classes=defaultdict(list)
    for group,pages in frozen["pages"].items():
        totals=defaultdict(Counter)
        costs=defaultdict(Counter)
        combo=Counter()
        for row in pages:
            t,b=observation(row["words"]); h=digest((t,b))
            assert h==row["input_sha256"]
            classes[h].append((group,row))
            gold=list(map(link,row["gold"]))
            out,reasons,stats=compare_variants(t,b,gold,list(map(tuple,row["empty"])))
            actual=saved.pop((group,row["key"]))
            assert actual["input_sha256"]==h
            assert out=={k:list(map(link,v)) for k,v in actual["outputs"].items()}
            assert reasons==[(link(p),tuple(rs)) for p,rs in actual["reasons"]]
            assert stats==actual["stats"]
            assert all(out[k]==list(map(link,v)) for k,v in row["outputs"].items())
            verify_invariance(t,b,out,reasons,[(1,31,19),(2,17,31)])
            for name,items in stats.items(): totals[name].update(items)
            for _,rs in reasons: combo["+".join(rs) or "allow"]+=1
            ft,ff=intersect(out["full"],gold),subtract(out["full"],gold)
            for name in ("M","S","R","T","shared"):
                alt=out["base_shared" if name=="shared" else "without_"+name]
                at,af=intersect(alt,gold),subtract(alt,gold)
                costs[name].update(dict(tp_recovered=len(subtract(at,ft)),tp_lost=len(subtract(ft,at)),
                                        fp_added=len(subtract(af,ff)),fp_removed=len(subtract(ff,af))))
        groups[group]=totals;prices[group]=costs;causes_by_group[group]=combo
    assert not saved and groups==expected["groups"] and prices==read(L/"prices.json")
    controls=read(L/"controls.json")
    obs=set()
    fail=[]
    for row in controls["cases"]:
        t,b=observation(row["words"]); obs.add(digest((t,b)))
        assert t==row["text"] and b==[tuple(x) if x else None for x in row["boxes"]]
        gold=[link(x[1:4]) for x in row["gold"]]
        out,control_reasons,stats=compare_variants(t,b,gold,list(map(tuple,row["empty"])))
        assert out=={k:list(map(link,v)) for k,v in row["outputs"].items()}
        assert control_reasons==[(link(p),tuple(r)) for p,r in row["reasons"]]
        assert stats==row["stats"]
        key=row["key"]
        if key.startswith("4.04-05/"):
            _,dx,dy=key.split("/")
            dx,dy=int(dx),int(dy)
            city=next((p,rs) for p,rs in control_reasons if p[0]=="ГОРОД")
            expected=("T",) if dx==-1 and 20<dy<=40 else ()
            assert city[1]==expected and tuple(row["focus_causes"])==expected
            assert stats["full"]["tp"]==(1 if expected else 2)
        if key in ("4.03/refusal","4.07/neighbor"):
            assert any(p[0]=="ГОРОД" and rs==("R",) for p,rs in control_reasons)
            assert stats["full"]["tp"]==1 and stats["full"]["new_fp"]==0
        if key=="M/isolated":
            assert any(rs==("M",) for _,rs in control_reasons)
            assert stats["full"]["tp"]==1 and stats["without_M"]["new_fp"]==1
        if key in ("S/value","S/note"):
            assert control_reasons and control_reasons[0][1]==("S",)
            assert stats["full"]["tp"]==0 and stats["without_S"]["tp"]==(key=="S/value")
        if stats["full"]["new_fp"] or stats["full"]["lost_tp"]: fail.append(key)
    assert len(obs)==23 and len(controls["cases"])==26 and fail==controls["checks"]["4.10/full_failures"]
    bounds=optimal_bounds(classes)
    target=read(G/"bounds.json")
    assert bounds["counts"]==target["counts"]
    assert json.loads(json.dumps(bounds["exceptions"]))==sorted(target["exceptions"],key=lambda x:(x["group"],x["key"]))
    # Snapshots, role/coordinate/count mutation and no compensation for changed FP.
    r=frozen["pages"]["layout"][0]; words=[(s,tuple(b)) for s,b in r["words"]]
    h=digest(observation(words)); assert h==r["input_sha256"]
    s,(x,y,right,bottom)=words[0]
    assert digest(observation([(s+"X",(x,y,right,bottom))]+words[1:]))!=h
    assert digest(observation([(s,(x+1,y,right+1,bottom))]+words[1:]))!=h
    a=("ГОРОД",(0,0,10,10),(20,0,30,10))
    wrong=("БАНК",a[1],a[2]); shifted=(a[0],a[1],(21,0,31,10))
    p=Page("","",(100,100),[],[("a",*a,[])],[],[])
    out={"46a":[a,wrong],"wrong_role":[wrong,wrong],"shift":[shifted,wrong],"repeat":[a,a]}
    negative=scores([a],out,[])
    assert negative==measure(p,out)
    assert (negative["wrong_role"]["lost_tp"],negative["wrong_role"]["new_fp"])==(1,1)
    assert (negative["shift"]["lost_tp"],negative["shift"]["new_fp"])==(1,1)
    assert (negative["repeat"]["new_fp"],negative["repeat"]["removed_fp"])==(1,1)
    return dict(groups=groups,prices=prices,reason_combinations=causes_by_group,
                unique_observations=len(classes),controls=dict(count=len(controls["cases"]),unique=len(obs),failures=fail),
                bounds=bounds,negative=negative,fresh=fresh())
if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True,ensure_ascii=False,separators=(',',':')))
