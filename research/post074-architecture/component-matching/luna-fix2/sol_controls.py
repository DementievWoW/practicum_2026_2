"""Replay Sol's frozen physical probes with the corrected trace."""
import json
from pathlib import Path
from corpus import observation
from experiment import infer,graph,methods
from run import score,contamination
from coverage import verify,norm
H=Path(__file__).resolve().parent
S=H.parent/'sol'
def main():
    probes=json.loads((S/'probes.json').read_text())['probes']
    probes+=json.loads((H.parent/'sol-fix1/probes.json').read_text())['probes'][-4:]
    rows=[]
    for p in probes:
        text,boxes=observation(p)
        out,tr=infer(text,boxes); tr=norm(tr)
        z,i=verify(text,boxes,tr)
        for m,pred in out.items():
            got=norm(dict(**score(pred,p['gold'],out['base']),
                          **contamination(pred,p,dict(gold=p['gold'],empty=p['empty']))))
            assert got==p['metrics'][m],(p['name'],m)
        rows.append(dict(name=p['name'],groups=len(tr['groups']),outside=tr['outside'],
                         zero_edges=z,isolated_empty_left=i))
    # A non-label on the same header row is outside the block, not a value.
    p=dict(words=[['City',[100,40,132,60]],['Remark',[500,40,548,60]],
                  ['Bank',[800,40,832,60]],['Vandoria',[100,76,164,96]]])
    text,boxes=observation(p); out,tr=infer(text,boxes); tr=norm(tr)
    verify(text,boxes,tr)
    assert tr['outside']==[dict(text='Remark',box=[500,40,548,60],reason='nonlabel_on_header')]
    assert all(v[0]!='Remark' for g in tr['groups'] for v in g['raw']['values'])
    # Fractional-height boundary from the independent review.
    from methods import Cell
    _,g=graph([Cell((100,40,132,60),'City')],
        [Cell((212,76,260,97),'Mivora'),Cell((213,120,261,141),'Lenvia')],20.5)
    assert g['matrix']==[[22,0]] and g['zeros'][0]['reasons']==['dx']
    print(json.dumps(dict(probes=rows,header_nonlabel=True,fractional=True),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
