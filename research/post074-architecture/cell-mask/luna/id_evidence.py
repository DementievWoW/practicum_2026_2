"""Attach evidence to each of the 50 unchanged plan IDs."""
import json,re
from pathlib import Path
H=Path(__file__).resolve().parent
def main():
    plan=(H.parent/'PLAN.md').read_text()
    entries=re.findall(r'^- ([1-5]\.\d\d)\. (.+)$',plan,re.M)
    refs=[
      'dependencies.sha256; compare-before.json; predecessor report',
      'inputs.json; value-replacement.json; controls.json 1.09',
      'inputs.json physical.size/words; audit.json',
      'summary.json one_pixel_differences; coordinate_pairs_checked',
      'summary.json strata.case.C/D/F; inputs.json registry',
      'summary.json strata.case.H; inputs.json registry',
      'compare-before.json; 48/78/314 asserted in controls.py',
      'frozen.sha256; audit.json; results.json transforms',
      'controls.py validate_registry; results.json unowned_registry',
      'frozen.sha256; value-replacement.json; before-snapshot.sha256',
      'controls.json 2.01 malformed masks; raster.py decode',
      'results.json traces.rooms; audit.json full partition',
      'reference.py expected_rooms; audit.json',
      'results.json traces.word_regions; controls.json 4.03',
      'results.json traces.rooms.selected; controls.json 2.05',
      'results.json traces.rooms.fragments/selected/reason',
      'results.json metrics; regression.json; component-matching/luna-fix2',
      'summary.json automatic_5_06; controls.json 4.08',
      'summary.json coordinate_pairs_checked; results.json metrics',
      'summary.json operations; results.json traces.operations',
      'summary.json total/strata; results.json metrics',
      'summary.json ownership_split/strata; results.json metrics.input',
      'summary.json strata.case.A/B/E/G; one_pixel_differences',
      'summary.json strata.case.C/D/F; results.json traces',
      'summary.json strata.case.H; inputs.json registry',
      'results.json unowned_registry/unassigned_hits; summary.json',
      'results.json transforms; audit.json inverse_full_partition_and_triples',
      'controls.json 3.08 live thickness; controls.py',
      'regression.json; results.json replay; compare_before.py',
      'summary.json; results.json exact triple lists',
      'controls.json 4.01 exhaustive 3x3',
      'controls.json 4.02 topology; 4.09 gap positions',
      'controls.json 4.03 boundary words; controls.py pair.4.3',
      'controls.json 4.04 label/value',
      'controls.json 4.05 coupled mutations; audit.json',
      'controls.json 4.06 pixel partition mutations; audit.json',
      'controls.json 4.07 inverse; audit.json transforms',
      'controls.json 4.08 collision/multiset',
      'controls.json 4.09 gap positions',
      'repeats.json; controls.json; audit.json',
      'inputs.json; results.json; summary.json; manifest.sha256',
      'repeats.json; regression.json; compare-before.json',
      'Pending independent Sol 5.03; audit.py is author-side only',
      'Pending independent Sol 5.04; controls.py is author-side only',
      'Provisional hypothesis supported on A/C/D only; summary.json geometry_hypothesis_5_05',
      'Rejected for both hybrids; summary.json automatic_5_06',
      'summary.json strata.case.B/E/F/G/H; results.json metrics',
      'Pending independent review and coordinator decision',
      'REPORT.md limitations; parent retains state and owner decisions',
      'Parent coordination pending; no state or fleet changes by author'
    ]
    assert len(entries)==len(refs)==50
    assert [i for i,t in entries]==[f'{g}.{j:02}' for g in range(1,6) for j in range(1,11)]
    return [dict(id=i,criterion=t,evidence=ref,
                 status=('pending_independent' if i in ('5.03','5.04','5.08','5.10') else
                         'provisional' if i in ('5.05','5.07') else
                         'not_admitted' if i=='5.06' else 'author_evidence'))
            for (i,t),ref in zip(entries,refs)]
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
