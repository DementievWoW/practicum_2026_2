"""Preserve all plan criteria; attach fix1 evidence without rewriting original claims."""
import json,re
from pathlib import Path
H=Path(__file__).resolve().parent
L=H.parent/'luna'
def main():
    old=json.loads((L/'id-evidence.json').read_text())
    plan=re.findall(r'^- ([1-5]\.\d\d)\. (.+)$',(H.parent/'PLAN.md').read_text(),re.M)
    assert [(r['id'],r['criterion']) for r in old]==plan
    assert [i for i,t in plan]==[f'{g}.{j:02}' for g in range(1,6) for j in range(1,11)]
    extra={
      '1.01':'audit.json count; attacks.json coupled mutations',
      '1.02':'audit.json changed; frozen luna/value-replacement.json and compare-before.json',
      '1.03':'audit.json; source specification and geometry',
      '1.04':'luna/summary.json one_pixel_differences; audit.json',
      '1.05':'audit.json strata; controls.json',
      '1.06':'audit.json strata; attacks.json',
      '1.07':'audit.json count; luna/compare-before.json',
      '1.08':'audit.json transforms; repeats.json',
      '1.09':'audit.py verify_trace, verify_partition and registry reconstruction',
      '1.10':'luna/frozen.sha256; repeats.json dependency checks',
      '2.01':'luna/regression.json malformed masks; repeats.json',
      '2.02':'audit.py verify_partition; audit.json count',
      '2.03':'audit.py verify_trace; audit.json',
      '2.04':'audit.py verify_partition, verify_trace; attacks.json',
      '2.05':'luna/regression.json touch/overlap; attacks.json',
      '2.06':'audit.py verify_trace; attacks.json selected/fragments',
      '2.07':'audit.py merge_policy; audit.json totals',
      '2.08':'audit.py merge_policy; attacks.json wrong_merge_conflict_count',
      '2.09':'audit.json totals; luna/results.json metrics',
      '2.10':'audit.json strata; luna/summary.json operations',
      '3.01':'audit.json totals; luna/results.json',
      '3.02':'audit.json strata; luna/summary.json ownership_split',
      '3.03':'audit.json strata; controls.json pair403',
      '3.04':'audit.json strata; luna/results.json traces',
      '3.05':'audit.py verify_trace; audit.json strata',
      '3.06':'audit.py unowned_registry and unassigned_hits; audit.json',
      '3.07':'audit.py normalize_rooms, inverse_box; attacks.json duplicate_transform/missing_transform_method',
      '3.08':'controls.json live_thickness; controls.py topology',
      '3.09':'repeats.json; luna/regression.json; audit.py replay',
      '3.10':'audit.json totals; luna/results.json exact triples',
      '4.01':'luna/regression.json exhaustive 3x3; controls.py BFS; repeats.json',
      '4.02':'luna/regression.json topology; controls.json gap409',
      '4.03':'controls.json pair403 four physical combinations; luna/regression.json',
      '4.04':'luna/regression.json label/value; repeats.json',
      '4.05':'attacks.json coupled_word_and_gold/coupled_mask_hash/missing_annotation',
      '4.06':'attacks.json same_area_disconnected_pixels/false_bad_trace/false_conflicts_trace',
      '4.07':'audit.py normalize_rooms/inverse_box; attacks.json duplicate_transform/missing_transform_method',
      '4.08':'luna/regression.json collision/multiset; audit.py merge_policy',
      '4.09':'controls.json gap409 25 exact pixel sets, edge and histogram',
      '4.10':'repeats.json two clean rounds; luna/regression.json',
      '5.01':'audit.json totals/strata; luna/results.json',
      '5.02':'repeats.json; dependencies.sha256',
      '5.03':'audit.py baseline and exact metrics; sol/REPORT.md',
      '5.04':'attacks.json; controls.json; independent content audit',
      '5.05':'luna/summary.json geometry_hypothesis_5_05; audit.json strata',
      '5.06':'luna/summary.json automatic_5_06; 6 new FP vs base, 18 lost component TP',
      '5.07':'audit.json strata; controls.json gap409',
      '5.08':'Independent Sol review pending; sol/REPORT.md applies to prior package',
      '5.09':'REPORT.md limitations; dependencies.sha256',
      '5.10':'Coordinator decision pending; no state, journal or fleet changes'
    }
    assert set(extra)=={i for i,t in plan}
    return [dict(id=r['id'],criterion=r['criterion'],previous_evidence=r['evidence'],
                 fix1_evidence=extra[r['id']],status=r['status']) for r in old]
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
