import json,copy
from check import *
from experiment import methods

def make(entries): return [[s,[x,y,x+8*len(s),y+h]] for s,x,y,h in entries]
def p(s,x,y): return (s,x,y,20)

def check_page(name,words,owners,empty=()):
    out,trace=infer(*obs(words)); trace=norm(trace); gold=[]
    for k,i,*js in owners:
        l=words[i][1]; fr=[words[j][1] for j in js]; gold.append([k,l,union(fr),fr])
    empties=[words[i][1] for i in empty]
    for group in trace['groups']:
        for mode in ('raw','joined'): graph_check(group[mode],20)
    results={m:measure(pred,gold,out['base'],words,empties) for m,pred in out.items()}
    # The physical words, independent geometry and owner registry remain fixed under inference.
    shifted=[[s,[2*b[0]+7,2*b[1]+13,2*b[2]+7,2*b[3]+13]] for s,b in reversed(words)]
    tx=lambda b:(2*b[0]+7,2*b[1]+13,2*b[2]+7,2*b[3]+13)
    alt,_=infer(*obs(shifted))
    for m in out: assert Counter((k,tx(l),tx(v)) for k,l,v in out[m])==Counter(alt[m]),(name,m)
    return dict(name=name,words=words,gold=gold,empty=empties,metrics=results,trace=trace)

def main():
    probes=[]
    entries=[]; owners=[]
    for row in range(2):
        for i in range(8):
            x=80+236*i+(i%2)*12; y=40+168*row; k,s,v=[('ГОРОД','City','Vandoria'),('БАНК','Bank','Faycredit'),('ДОЛЖНОСТЬ','Occupation','Miravel'),('СТРАНА','Citizenship','Zelvia')][(i+row)%4]
            j=len(entries); entries.extend([p(s,x,y),p(v,x+(31 if i==4 and not row else 0),y+36)]); owners.append([k,j,j+1])
    wide=check_page('wide-8-varied-pitch',make(entries),owners); assert wide['metrics']['hybrid']['tp']==16; probes.append(wide)
    # A true tie, plus an isolated label on the same row.
    words=make([p('City',100,40),p('City',280,40),p('Bank',700,40),p('Dovaria',190,76)])
    left=check_page('tie-left',words,[['ГОРОД',0,3]],[1,2]); right=check_page('tie-right',words,[['ГОРОД',1,3]],[0,2]); assert left['trace']==right['trace']; assert left['metrics']['hybrid']['predictions']==right['metrics']['hybrid']['predictions']==[]; assert len(left['trace']['groups'][0]['raw']['components'])==2; probes.extend([left,right])
    # Same words, different ownership. Note is geometrically valid as a singleton city.
    words=make([p('City',100,40),p('Bank',500,40),p('Mivora',100,76),p('Nexfund',500,76)])
    real=check_page('value',words,[['ГОРОД',0,2],['БАНК',1,3]]); note=check_page('note',words,[['БАНК',1,3]],[0]); assert real['trace']==note['trace']; assert note['metrics']['hybrid']['fp']==1
    probes.extend([real,note])
    # A row entirely without values, adjacent to nonempty section. Check whether isolation is actually retained in trace.
    words=make([p('City',100,40),p('Bank',500,40),p('City',100,200),p('Bank',500,200),p('Vandoria',100,236),p('Faycredit',500,236),p('Occupation',100,400)])
    empty=check_page('empty-rows',words,[['ГОРОД',2,4],['БАНК',3,5]],[0,1,6]); probes.append(empty)
    seen={tuple(b) for g in empty['trace']['groups'] for s,b in g['raw']['labels']}; missing=[list(words[i][1]) for i in (0,1,6) if tuple(words[i][1]) not in seen]
    assert missing==[] and len(empty['trace']['groups'])==3
    # Prefix and no-label rows are outside assignment blocks, but need explicit accounting.
    for tag,words,owners in [('leading-unowned',make([p('Zevora',100,20),p('City',100,120),p('Vandoria',100,156)]),[['ГОРОД',1,2]]),('no-label',make([p('Zevora',100,40),p('Nexfund',500,76)]),[])]:
        assessment=check_page(tag,words,owners); probes.append(assessment)
        assert all(tuple(words[0][1])!=tuple(b) for g in assessment['trace']['groups'] for s,b in g['raw']['values'])
        reason='before_first_label' if tag=='leading-unowned' else 'no_label'
        assert assessment['trace']['outside'][0]==dict(text=words[0][0],box=words[0][1],reason=reason)
    # Test raw inference invariance against a counterfactual merge implementation.
    words=make([p('City',100,40),p('Vandoria',100,76),p('Miroven',100,98)])
    original=check_page('merged-note',words,[['ГОРОД',0,1]]); probes.append(original)
    old=methods.merge_lines
    try:
        methods.merge_lines=lambda top,below,h,trace: sorted(c for row in below for c in row)
        changed,t=infer(*obs(words)); t=norm(t)
    finally: methods.merge_lines=old
    assert original['trace']['groups'][0]['raw']==t['groups'][0]['raw']; assert original['metrics']['raw_forced']['predictions']==measure(changed['raw_forced'],original['gold'],changed['base'],words)['predictions']
    # Fractional median height, integer doubled weights, threshold inclusion.
    from experiment import graph
    h=20.5; supplied=graph([methods.Cell((100,40,132,60),'City')],[methods.Cell((212,76,260,97),'Mivora'),methods.Cell((213,120,261,141),'Lenvia')],h)
    fractional=norm(supplied[1]); graph_check(fractional,h); assert fractional['matrix']==[[22,0]] # 5.5h=112.75: second is outside
    # Same-row note must be counted outside, no new edge, and empty rows never support a solitary assignment.
    mixed=make([p('City',100,40),p('Remark',500,40),p('Bank',800,40),p('Vandoria',100,76)])
    mp=check_page('mixed-header',mixed,[['ГОРОД',0,3]],[2]); probes.append(mp)
    assert mp['trace']['outside']==[dict(text='Remark',box=mixed[1][1],reason='nonlabel_on_header')]
    singleton=make([p('City',100,40),p('Vandoria',100,76)])
    extra=singleton+make([p('Bank',100,240),p('Occupation',500,240)])
    a=check_page('solo',singleton,[['ГОРОД',0,1]]); b=check_page('solo-plus-empty',extra,[['ГОРОД',0,1]],[2,3]); probes.extend([a,b]); assert a['metrics']['supported']['predictions']==b['metrics']['supported']['predictions']==[]
    all_empty=make([p('City',100,40),p('Bank',500,40),p('Occupation',100,200)])
    e=check_page('all-empty',all_empty,[],[0,1,2]); probes.append(e)
    assert len(e['trace']['groups'])==2 and all(all(v==[] for v in group['raw']['matrix']) for group in e['trace']['groups'])
    print(json.dumps(dict(probes=probes,missing_isolates=missing,merge_invariance=True,fractional=fractional),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
