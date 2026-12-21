"""Replay accepted 50 single and 60 paired geometry states in upright coordinates."""
import importlib.util,json
from pathlib import Path
from collections import Counter
from run import score,key,items
from experiment import infer
H=Path(__file__).resolve().parent
G=H.parents[1]/'geometry-recheck'/'luna'
spec=importlib.util.spec_from_file_location('geometry_replay_source',G/'run.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
    d=json.loads((G/'inputs.json').read_text())
    old=json.loads((G/'metrics.json').read_text())
    records=[]; missing38=[]
    def replay(p,prev,tag):
        text,boxes=mod.observation(p)
        out,tr=infer(text,boxes)
        from source import restore
        size=p['size']; angle=p['angle']%360
        w,h=size[::-1] if angle%180 else size
        physical={}
        for name,pairs in out.items():
            physical[name]=[]
            for k,label,value in pairs:
                a=mod.rot(label,size,angle); b=mod.rot(value,size,angle)
                assert a==restore(label,angle,w,h) and b==restore(value,angle,w,h)
                assert mod.inverse(a,size,angle)==tuple(label)
                assert mod.inverse(b,size,angle)==tuple(value)
                physical[name].append((k,a,b))
        gold=[g[:3] for g in p['gold']]
        met={k:score(v,gold,out['base']) for k,v in out.items()}
        for k in ('tp','fp','fn'): assert met['base'][k]==prev['46a'][k]
        records.append(dict(tag=tag,physical=physical,metrics=met))
        return met
    for i,s in enumerate(d['singles']):
        met=replay(s['probe'],old['singles'][i],f'single.{i}')
        if s['factor']=='columns':
            common=None
            for v in old['singles'][i].values():
                c=Counter({key(t):n for t,n in v['fn_list']})
                common=c if common is None else common&c
            for k,n in common.items():
                pred=Counter({key(t):v for t,v in met['hybrid']['predictions']})
                missing38.append(dict(page=i,triple=[k[0],k[1],k[2]],count=n,recovered=min(n,pred[k])))
    for i,p in enumerate(d['pairs']):
        for j,state in enumerate(p['states']):
            replay(state,old['pairs'][i]['states'][j],f'pair.{i}.{j}')
    print(json.dumps(dict(records=records,prior_common_misses=missing38),ensure_ascii=False,sort_keys=True,separators=(',',':')))
if __name__=='__main__': main()
