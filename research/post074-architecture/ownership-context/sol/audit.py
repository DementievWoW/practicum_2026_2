"""Independent local review. Only synthetic strings and coordinate arithmetic."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
LAB = STAGE.parent
LUNA = STAGE / 'luna'
GUARD = LAB / 'ownership-guard/luna'
sys.path[:0] = [str(LUNA), str(GUARD), str(LAB / 'ownership-cycle/luna'), str(LAB)]
from context import solve
from source import columns, restore
from guard import evaluate


def read(path):
    return json.loads(path.read_text())


def link(row):
    return row[0], tuple(row[1]), tuple(row[2])


def normalized(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


def observe(words):
    sorted_words = sorted(words, key=lambda w: (w[1][1], w[1][0], w[0]))
    chars, coords = [], []
    for i, (word, box) in enumerate(sorted_words):
        x,y,r,b = box
        if i:
            chars.append('\n'); coords.append(None)
        for j,c in enumerate(word):
            chars.append(c)
            coords.append(None if c == ' ' else (x+(r-x)*j//len(word),y,x+(r-x)*(j+1)//len(word),b))
    return ''.join(chars), coords


def hash_obs(obs):
    return hashlib.sha256(json.dumps(obs, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()


def rect(s,x,y): return x,y,x+8*len(s),y+20


def hull(a,b): return min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])


def metrics(gold, answers, base):
    g,a,b = map(Counter,(gold,answers,base))
    tp,fp = a & g, a - g
    bt,bf = b & g, b - g
    return dict(tp=tp.total(),fp=fp.total(),fn=(g-a).total(),gain_tp=(tp-bt).total(),lost_tp=(bt-tp).total(),new_fp=(fp-bf).total(),removed_fp=(bf-fp).total(),empty_fp=0)


# Construct independent model directly from declared design, before reading outcome.
DICTIONARIES = ((('Город','ГОРОД','Лумир','Велар'),('Банк','БАНК','Зетфонд','Мирбанк')),
                (('City','ГОРОД','Orbella','Vela'),('Bank','БАНК','Faycredit','Noren')))
METHODS = ('46a','full','one','two')


def expected(lang, role, dy, ctx):
    label,kind,head,tail=DICTIONARIES[lang][role]
    other,okind,ohead,_=DICTIONARIES[lang][1-role]
    dx={21:-3,30:0,39:2}[dy]
    words=[(s,rect(s,x,y)) for s,x,y in [(label,40,105),(head,300,105),(tail,300+dx,105+dy),(other,620,105),(ohead,880,105)]]
    main=(kind,words[0][1],words[1][1])
    long=(kind,words[0][1],hull(words[1][1],words[2][1]))
    common=[(okind,words[3][1],words[4][1])]
    options={0:(),1:((label,kind,head),),2:((label,kind,head+' '+tail),),3:((label,kind,head),)*2,4:((label,kind,head+' '+tail),)*2,5:((label,kind,head),(label,kind,head+' '+tail)),6:((other,okind,head+' '+tail),),7:((label,kind,ohead),)}[ctx]
    votes=[[],[]]
    for i,(l,k,v) in enumerate(options):
        y=300+i*120
        lb,vb=rect(l,40,y),rect(v,300,y)
        words.extend([(l,lb),(v,vb)])
        common.append((k,lb,vb))
        if k==kind:
            for j,s in enumerate((head,head+' '+tail)):
                if v==s:votes[j].append(i+2)
    full=sorted(common)
    outs={'46a':[],'full':full,'review':[(main,long)]}
    for method,threshold in [('one',1),('two',2)]:
        selected=[p for p,v in zip((main,long),votes) if len(v)>=threshold]
        outs[method]=full+selected if len(selected)==1 and not all(votes) else full
    return words,[main,long],common,outs,[(main,long,votes)]


def verify(row, params, wrap):
    words, choices, common, outs, trace=expected(*params)
    gold=[choices[wrap],*common]
    # Full content, typed coordinates, exact role and votes — both alternatives kept outside automatic lists.
    assert row['words']==normalized(words)
    assert row['wrap']==wrap and row['context']==params[3] and row['dy']==params[2]
    assert row['input_sha256']==hash_obs(observe(words))
    assert row['gold']==normalized(gold)
    assert row['outputs']==normalized(outs)
    assert row['trace']==normalized(trace)
    assert row['stats']=={k:metrics(gold,outs[k],outs['46a']) for k in METHODS}
    return words,gold,outs,trace


def negative_probes(row,params,wrap):
    changes={
      'missing_pair':lambda r:r['gold'].pop(0),
      'hidden_role':lambda r:r['gold'].__setitem__(0,r['outputs']['review'][0][1-wrap]),
      'corrupt_vote':lambda r:r['trace'][0][2][0].append(99),
      'drop_vote':lambda r:r['trace'][0][2][0].clear(),
      'shift_reference_frame':lambda r:r['gold'][0][2].__setitem__(0,r['gold'][0][2][0]+1),
      'shift_review_frame':lambda r:r['outputs']['review'][0][0][2].__setitem__(0,r['outputs']['review'][0][0][2][0]+1),
      'duplicate_candidate':lambda r:r['outputs']['review'][0].append(r['outputs']['review'][0][0]),
      'review_as_automatic':lambda r:r['outputs']['one'].extend(r['outputs']['review'][0]),
      'forged_tp':lambda r:r['stats']['one'].__setitem__('tp',r['stats']['one']['tp']+1),
    }
    controls={}
    for name,mutate in changes.items():
        bad=deepcopy(row);mutate(bad)
        assert bad!=row,name
        try:verify(bad,params,wrap)
        except AssertionError:controls[name]='rejected'
        else:raise AssertionError(name)
    return controls


def move(b,m,x,y):return tuple(m*n+(x if i%2==0 else y) for i,n in enumerate(b))
def move_link(p,*args):return p[0],move(p[1],*args),move(p[2],*args)


def turn_independent(b, angle, width=1200, height=900):
    if b is None:return None
    corners=[(x,y) for x in (b[0],b[2]) for y in (b[1],b[3])]
    operations={0:lambda x,y:(x,y),90:lambda x,y:(y,width-x),180:lambda x,y:(width-x,height-y),270:lambda x,y:(height-y,x)}
    points=[operations[angle](*q) for q in corners]
    return min(x for x,y in points),min(y for x,y in points),max(x for x,y in points),max(y for x,y in points)


def fresh():
    probes=[]
    def run(name,items,expect_review,expect_vote=None):
        w=[(s,rect(s,x,y)) for s,x,y in items]
        obs=observe(w); out,tr=solve(*obs)
        own=[t for t in tr if t[0][1]==w[0][1]]
        actual=bool(own)
        vote=None if not own else [len(v) for v in own[0][2]]
        status=actual==expect_review and (expect_vote is None or vote==expect_vote)
        probes.append(dict(name=name,words=w,expect_review=expect_review,expect_votes=expect_vote,actual_review=actual,votes=vote,outputs=out,trace=tr,pass_=status))
    core=[('City',81,91),('Vironia',341,91),('Teral',339,130),('Bank',700,91),('Novafund',960,91)]
    repeat=[('City',81,331),('Vironia Teral',341,331)]
    run('fresh-long-repeat',core+repeat,True,[0,1])
    run('no-tail',core[:2]+core[3:]+repeat,False)
    run('tail-out-of-horizontal-range',core[:2]+[('Teral',397,130)]+core[3:]+repeat,False)
    run('competing-tail',core+[('Brava',341,112)]+repeat,False)
    run('next-label-same-row',core+[('City',81,130)]+repeat,False)
    # Same column: next City starts after bottom of old first row and before tail. The printed boundary is observed.
    run('next-label-between',core+[('City',81,112)]+repeat,False)
    run('next-label-between-no-vote',core+[('City',81,112)],False)
    run('next-label-between-two-votes',core+[('City',81,112)]+repeat+[('City',81,451),('Vironia Teral',341,451)],False)
    for dy in (20,21,40,41):
        run('dy-'+str(dy),core[:2]+[('Teral',339,91+dy)]+core[3:]+repeat,20<dy<=40)
    return probes


def main():
    data=read(LUNA/'results.json')
    rows=data['rows']; params=list(product(range(2),range(2),(21,30,39),range(8)))
    assert len(rows)==192
    seen=set(); totals={k:Counter() for k in METHODS}; relative_full={k:Counter() for k in METHODS}
    paired=Counter(); geom=rotations=0; slices=defaultdict(lambda:defaultdict(Counter))
    for index,p in enumerate(params):
        a,b=rows[2*index:2*index+2]
        w,_,out,trace=verify(a,p,0); _,_,_,_=verify(b,p,1)
        assert a['input_sha256']==b['input_sha256'] and a['input_sha256'] not in seen;seen.add(a['input_sha256'])
        obs=observe(w); actual,actual_trace=solve(*obs)
        assert normalized(actual)==a['outputs'] and normalized(actual_trace)==a['trace']
        assert columns.parts(*obs)==out['46a'] and evaluate(*obs)[1]['full']==out['full']
        for angle in (0,90,180,270):
            reconstructed=[restore(turn_independent(box,angle),angle,1200,900) for box in obs[1]]
            assert reconstructed==obs[1]
            assert solve(obs[0],reconstructed)==(actual,actual_trace)
            rotations+=1
        for settings in ((1,17,31),(2,29,53)):
            moved=[None if box is None else move(box,*settings) for box in obs[1]]
            got,tr=solve(obs[0],moved)
            for key,answers in actual.items():
                exp=[tuple(move_link(q,*settings) for q in pair) for pair in answers] if key=='review' else [move_link(q,*settings) for q in answers]
                assert got[key]==exp,(p,settings,key)
            assert tr==[(move_link(s,*settings),move_link(t,*settings),v) for s,t,v in actual_trace];geom+=1
        for row in (a,b):
            gold=list(map(link,row['gold'])); main,neighbor,*repeats=gold
            for k in METHODS:
                stat=metrics(gold,out[k],out['46a']); totals[k].update(stat)
                relative_full[k].update(metrics(gold,out[k],out['full']))
                mp=[q for q in out[k] if q[1]==main[1]]
                extra=dict(main_tp=int(main in mp),main_fp=sum(q!=main for q in mp),main_none=int(not mp),neighbor_fp=sum(q[1]==neighbor[1] and q!=neighbor for q in out[k]),repeat_fp=sum(q[1] in {r[1] for r in repeats} and q not in gold for q in out[k]))
                totals[k].update(extra)
                for bucket in (f'context:{p[3]}',f'dy:{p[2]}',f'slice:{row["wrap"]}'):
                    slices[bucket][k].update(stat)
                    slices[bucket][k].update({name:extra[name] for name in ('main_tp','main_fp')})
            assert len(out['review'])==1 and len(out['review'][0])==2 and main in out['review'][0];paired['review_covered']+=1
        for k in ('one','two'):
            mp=[q for q in out[k] if q[1]==out['review'][0][0][1]]
            if mp:
                assert len(mp)==1 and sum(mp[0] in list(map(link,row['gold'])) for row in (a,b))==1;paired[k+'_one_of_two']+=1
            else:paired[k+'_abstained']+=1
    assert len(seen)==data['observations']==96 and data['annotations']==192
    assert {**totals,'review':{'fields':192,'covered':192,'absent':0}}==data['totals']
    assert slices==data['slices']
    # independently replay all previous 229 frozen observations and compare published full.
    old=read(LAB/'ownership-cycle/luna/results.json'); guard=read(GUARD/'results.json')
    saved={(r['group'],r['key']):r for r in guard['rows']}
    old_count=Counter(); prior=[]
    for group,entries in old['pages'].items():
        for item in entries:
            obs=observe(item['words']); assert hash_obs(obs)==item['input_sha256']
            out,tr=solve(*obs); ref=saved[group,item['key']]
            assert out['full']==list(map(link,ref['outputs']['full']))
            prior.append(dict(group=group,key=item['key'],full_equal=True,one_diff=out['one']!=out['full'],two_diff=out['two']!=out['full'],review_fields=len(out['review'])))
            old_count.update(pages=1,one_changes=out['one']!=out['full'],two_changes=out['two']!=out['full'],review_fields=len(out['review']))
    assert prior==data['previous'] and old_count['pages']==data['previous_replayed']==229
    mutations=negative_probes(rows[2*3],params[3],0)
    fresh_results=fresh()
    return dict(observations=96,annotations=192,totals=totals,relative_full=relative_full,paired=paired,geometry_transforms=geom,rotation_roundtrips=rotations,previous=old_count,mutations=mutations,fresh=fresh_results)

if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
