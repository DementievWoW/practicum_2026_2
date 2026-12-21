"""Content-based attacks against coverage.verify, without saved-result equality."""
import copy,json
from pathlib import Path
from corpus import observation
from coverage import verify,graph_check,norm
from experiment import graph,methods
H=Path(__file__).resolve().parent
S=H.parent/'sol-fix1'
def reject(fn):
    try: fn()
    except (AssertionError,KeyError,IndexError,ValueError,TypeError): return
    raise AssertionError('forgery accepted')
def main():
    data=json.loads((S/'mutations.json').read_text())
    rows=[]
    for attack in data['mutations']:
        text,boxes=observation(attack)
        reject(lambda:verify(text,boxes,attack['modified']))
        rows.append(attack['name'])
    probes=json.loads((S/'probes.json').read_text())['probes']
    for p in probes:
        verify(*observation(p),p['trace'])
    # Equal-sized partitions and coupled mutations, with valid matrices preserved.
    p=next(p for p in probes if p['name']=='all-empty')
    t=copy.deepcopy(p['trace']); c=t['groups'][0]['raw']['components']
    c[1]=copy.deepcopy(c[0])
    reject(lambda:verify(*observation(p),t))
    p=next(p for p in probes if p['name']=='value')
    t=copy.deepcopy(p['trace']); g=t['groups'][0]
    g['raw']['components'][0]['detail']['chosen']=[]
    g['raw']['components'][0]['detail']['removals']=[]
    reject(lambda:verify(*observation(p),t))
    t=copy.deepcopy(p['trace']); g=t['groups'][0]
    g['common']=[]; t['conflicts']=[0,0]
    reject(lambda:verify(*observation(p),t))
    t=copy.deepcopy(p['trace']); g=t['groups'][0]
    c=g['raw']['components'][0]
    c['detail']['removals'][0][2]=c['detail']['chosen']
    reject(lambda:verify(*observation(p),t))
    t=copy.deepcopy(p['trace']); c=t['groups'][0]['raw']['components'][0]
    c['detail']['removals'].append(copy.deepcopy(c['detail']['removals'][0]))
    reject(lambda:verify(*observation(p),t))
    # A different valid representative of a tie is allowed.
    top=[methods.Cell((100,40,132,60),'City')]
    vals=[methods.Cell((90,76,138,96),'Mivora'),methods.Cell((110,76,158,96),'Lenvia')]
    _,g=graph(top,vals,20); g=norm(g); graph_check(g,20)
    c=g['components'][0]; chosen=c['detail']['chosen'][0]; other=[0,1-chosen[1]]
    c['detail']['chosen']=[other]
    c['detail']['removals']=[[other,220, [chosen]]]
    graph_check(g,20)
    bad=copy.deepcopy(g); bad['components'][0]['detail']['removals'][0][2]=[other]
    reject(lambda:graph_check(bad,20))
    # Direct boundary trace independently validated at both integer and half heights.
    graph_check(data['threshold_trace'],20)
    _,g=graph(top,[methods.Cell((212,76,260,97),'Mivora'),
                      methods.Cell((213,120,261,141),'Lenvia')],20.5)
    graph_check(norm(g),20.5)
    print(json.dumps(dict(sol_attacks=rows,rejected=len(rows),additional_rejected=6,
                          sol_probes=len(probes),valid_tie_alternative=True,
                          thresholds=True),sort_keys=True,indent=2))
if __name__=='__main__': main()
