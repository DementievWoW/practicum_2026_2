"""Direct coordinator controls of empty blocks, unbound rows and edge limits."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


def main(directory):
    sys.path.insert(0,str(directory))
    from corpus import observation
    from experiment import infer,graph,methods
    result=json.loads((directory/'results.json').read_text())
    original=json.loads((ROOT/'luna/results.json').read_text())
    assert result['metrics']==original['metrics']
    checked=[]
    for i in [1,49]:
        g=result['traces'][i]['groups'][0]['raw']
        assert len(g['labels'])==1 and g['matrix']==[[]] and g['weight']==0
        assert len(g['components'])==1 and g['components'][0]['left']==[0] and not g['components'][0]['right']
        checked.append({'input':i,'labels':g['labels'],'matrix':g['matrix'],'component':g['components'][0]})
    words=[['Renvia',[20,20,68,40]],['City',[220,80,252,100]],['Note',[420,80,452,100]],['Bank',[220,200,252,220]]]
    output,trace=infer(*observation({'words':words}))
    assert [e['reason'] for e in trace['outside']]==['before_first_label','nonlabel_on_header']
    assert sum(len(g['raw']['labels']) for g in trace['groups'])==2 and all(not v for v in output.values())
    labels=[methods.Cell((100,40,132,60),'City')]
    values=[methods.Cell((210,76,250,96),'Xelvia'),methods.Cell((211,76,251,96),'Xelvia'),methods.Cell((100,60,130,80),'Bank'),methods.Cell((100,76,120,96),'1')]
    _,edge=graph(labels,values,20)
    assert edge['matrix']==[[20,0,0,0]]
    assert [z['reasons'] for z in edge['zeros']]==[['dx'],['dy','label_as_value'],['invalid']]
    return dict(empty_cases=checked,outside=trace['outside'],outside_words=words,edge_matrix=edge['matrix'],edge_zeros=edge['zeros'])


if __name__=='__main__':
    print(json.dumps(main(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'luna-fix1')),ensure_ascii=False,sort_keys=True,indent=2))
