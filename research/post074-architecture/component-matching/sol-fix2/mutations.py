"""Independent adversarial tests of the author coverage validator. In-memory only."""
from check import *
from experiment import graph,methods
sys.path.insert(0,str(L))
from coverage import verify,verify_all,graph_check as author_graph_check

def box(s,x,y): return [s,[x,y,x+8*len(s),y+20]]
def accepts(t,words):
    try: verify(*obs(words),t)
    except (AssertionError,KeyError,IndexError,ValueError): return False
    return True

def independent(w,t):
    # Expected block structure / raw cells obtained directly from the unmutated input.
    orig=norm(infer(*obs(w))[1])
    assert orig['outside']==t['outside']; assert orig['conflicts']==t['conflicts']; assert len(orig['groups'])==len(t['groups'])
    for ref,actual in zip(orig['groups'],t['groups']):
        assert ref['merge_fragments']==actual['merge_fragments'] and ref['common']==actual['common']
        for name in ('raw','joined'):
            a=actual[name]; r=ref[name]
            assert a['labels']==r['labels'] and a['values']==r['values']
            graph_check(a,20)
    return True

def main():
    empty=[box('City',100,40),box('Bank',500,40)]
    nonempty=empty+[box('Mivora',100,76),box('Faycredit',500,76)]
    leading=[box('Larven',100,10)]+nonempty
    rows=[]
    def test(name,words,mutation):
        good=norm(infer(*obs(words))[1]); assert accepts(good,words) and independent(words,good)
        changed=copy.deepcopy(good); mutation(changed)
        try: independent(words,changed)
        except (AssertionError,KeyError,IndexError,ValueError): rejected=True
        else: rejected=False
        assert rejected,name
        rows.append(dict(name=name,author_accepts=accepts(changed,words),independent_rejects=rejected,words=words,modified=changed))
    g=lambda t:t['groups'][0]['raw']
    def dup_component(t): g(t)['components'][1]=copy.deepcopy(g(t)['components'][0])
    test('empty_same_count_duplicate',empty,dup_component)
    test('empty_count_increased',empty,lambda t:g(t)['components'].append(copy.deepcopy(g(t)['components'][0])))
    test('empty_graph_removed',empty,lambda t:t['groups'].pop())
    test('empty_duplicate_label',empty,lambda t:g(t)['labels'].append(copy.deepcopy(g(t)['labels'][0])))
    test('nonempty_same_count_duplicate',nonempty,dup_component)
    test('nonempty_component_deleted',nonempty,lambda t:g(t)['components'].pop())
    test('nonempty_bad_index',nonempty,lambda t:g(t)['components'][0]['left'].__setitem__(0,99))
    test('nonempty_forged_weight',nonempty,lambda t:g(t).__setitem__('weight',g(t)['weight']+1))
    test('nonempty_forged_forced',nonempty,lambda t:g(t).__setitem__('forced',[]))
    test('nonempty_forged_alternative',nonempty,lambda t:g(t)['components'][0]['detail']['removals'][0].__setitem__(1,99))
    test('common_removed',nonempty,lambda t:t['groups'][0].__setitem__('common',[]))
    test('zero_reason',nonempty,lambda t:g(t)['zeros'][0].__setitem__('reasons',['invented']))
    test('zero_reason_duplicate',nonempty,lambda t:g(t)['zeros'].append(copy.deepcopy(g(t)['zeros'][0])))
    test('outside_duplicated',leading,lambda t:t['outside'].append(copy.deepcopy(t['outside'][0])))
    def cells(entries): return [methods.Cell(tuple(b),s) for s,b in entries]
    def duplicate_join(t):
        gg=t['groups'][0]; j=gg['joined']; values=j['values']; _,new=graph(cells(j['labels']),cells([*values,values[0]]),20); gg['joined']=norm(new)
    test('joined_duplicate_with_consistent_matrix',nonempty,duplicate_join)
    def false_merge(t):
        gg=t['groups'][0]; j=gg['joined']; a,b=j['values']; combined=[a[0]+' '+b[0],union([a[1],b[1]])]; _,new=graph(cells(j['labels']),cells([combined]),20)
        gg['joined']=norm(new); gg['merge_fragments']=[[a[1],b[1],combined[1]]]
    test('joined_unpermitted_merge_with_consistent_matrix',nonempty,false_merge)
    # Same frozen mutation bytes from prior review, independent of regeneration.
    past=load(N/'sol-fix1'/'mutations.json'); frozen=[]
    for row in past['mutations']:
        assert not accepts(row['modified'],row['words']),row['name']; frozen.append(row['name'])
    assert len(frozen)==16
    # Other required negative tests.
    def remove_chosen_and_bans(t):
        det=g(t)['components'][0]['detail']; det['chosen']=[]; det['removals']=[]
    test('chosen_and_bans_removed',nonempty,remove_chosen_and_bans)
    test('ban_duplicate',nonempty,lambda t:g(t)['components'][0]['detail']['removals'].append(copy.deepcopy(g(t)['components'][0]['detail']['removals'][0])))
    test('conflicts_forged',nonempty,lambda t:t.__setitem__('conflicts',[1,0]))
    test('common_and_conflict_counter_changed',nonempty,lambda t:(t['groups'][0].__setitem__('common',[]),t.__setitem__('conflicts',[0,0])))
    def banned_path(t):
        det=g(t)['components'][0]['detail']; det['removals'][0][2]=copy.deepcopy(det['chosen'])
    test('banned_edge_in_alternative',nonempty,banned_path)
    def bad_component_forced(t): g(t)['components'][0]['forced']=[]
    test('component_forced_removed',nonempty,bad_component_forced)
    def bad_partition_duplicate_index(t): g(t)['components'][0]['left'].append(0)
    test('duplicate_index_in_component',nonempty,bad_partition_duplicate_index)
    # Direct graph boundaries and all rejection reasons separately and jointly.
    top=[methods.Cell((100,40,132,60),'City')]
    vals=[methods.Cell((x,60+dy,x+48,80+dy),s) for x,dy,s in [(210,2,'Mivora'),(211,2,'Mivora'),(210,1,'Mivora'),(210,100,'Mivora'),(210,101,'Mivora'),(100,16,'none'),(100,16,'Bank'),(211,101,'none')]]
    _,trace=graph(top,vals,20); trace=norm(trace); graph_check(trace,20)
    assert trace['matrix']==[[20,0,0,20,0,0,0,0]]
    assert {tuple(z['reasons']) for z in trace['zeros']}=={('dx',),('dy',),('invalid',),('label_as_value',),('dx','dy','invalid')}
    # Positive alternative chosen in a physical tie; its rival is a valid ban path.
    tie_words=[box('City',100,40),box('City',280,40),box('Mivora',190,76)]
    t=norm(infer(*obs(tie_words))[1]); assert accepts(t,tie_words)
    alt=copy.deepcopy(t); c=alt['groups'][0]['raw']['components'][0]; det=c['detail']; edge=det['chosen'][0]; other=[1-edge[0],edge[1]]
    det['chosen']=[other]; det['removals']=[[other,det['removals'][0][1],[edge]]]
    assert accepts(alt,tie_words); graph_check(alt['groups'][0]['raw'],20)
    wrong=copy.deepcopy(alt); wrong['groups'][0]['raw']['components'][0]['detail']['removals'][0][2]=[other]
    assert not accepts(wrong,tie_words)
    # Order-independent components are valid; changing a diagnostic count is not an optimum test.
    valid=norm(infer(*obs(nonempty))[1]); reordered=copy.deepcopy(valid); reordered['groups'][0]['raw']['components'].reverse()
    assert accepts(reordered,nonempty)
    diagnostic=copy.deepcopy(valid); diagnostic['groups'][0]['raw']['components'][0]['detail']['scans']+=1
    assert accepts(diagnostic,nonempty)
    bad_diag=copy.deepcopy(valid); bad_diag['groups'][0]['raw']['components'][0]['detail']['scans']=-1
    assert not accepts(bad_diag,nonempty)
    frozen_inputs=load(L/'inputs.json')['physical']; frozen_traces=load(L/'results.json')['traces']; assert len(frozen_inputs)==len(frozen_traces)==112
    assert verify_all(frozen_inputs,frozen_traces)==(17656,2)
    empty_physical=sum(len(g['raw']['labels']) for t in frozen_traces for g in t['groups'] if not g['raw']['values'])
    empty_graph_vertices=sum(len(g[name]['labels']) for t in frozen_traces for g in t['groups'] for name in ('raw','joined') if not g[name]['values'])
    assert (empty_physical,empty_graph_vertices)==(2,4)
    terminal=[]
    for name,altered in [('missing',frozen_traces[:-1]),('repeat-instead',frozen_traces[:-1]+frozen_traces[-2:-1]),('repeat-appended',frozen_traces+[frozen_traces[-1]]),('swap-last-two',frozen_traces[:-2]+frozen_traces[-2:][::-1])]:
        try: verify_all(frozen_inputs,altered)
        except (AssertionError,KeyError,IndexError,ValueError): terminal.append(name)
        else: raise AssertionError(name)
    assert len(terminal)==4 and all(not row['author_accepts'] for row in rows)
    print(json.dumps(dict(frozen_attacks_rejected=frozen,terminal_mutations_rejected=terminal,isolated_empty_physical=empty_physical,isolated_empty_both_modes=empty_graph_vertices,positive_tie=True,component_reorder=True,diagnostic_scan_increase_accepted=True,negative_scan_rejected=True,author_false_accepts=[x['name'] for x in rows if x['author_accepts']],independent_rejected=len(rows),mutations=rows,threshold_trace=trace),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
