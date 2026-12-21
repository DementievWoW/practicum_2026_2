"""Per-page multiset differences against full filter for each ablation."""
from run import frozen, tup
from collections import Counter
import json
def main(replay):
    report={}
    for group,rows in frozen()['pages'].items():
        totals={}
        for row in rows:
            gold=Counter(map(tup,row['gold']))
            base=Counter(map(tup,row['outputs']['46a']))
            # Per-row reasons from the replay, matched by group and key.
            yield_row=next(r for r in replay['rows'] if r['group']==group and r['key']==row['key'])
            candidates=[(tup(p),rs) for p,rs in yield_row['reasons']]
            full=base+Counter(p for p,rs in candidates if not rs)
            for flag in ('M','S','R','T','shared'):
                alt=base+Counter(p for p,rs in candidates if flag=='shared' or not any(r!=flag for r in rs))
                ft,at=full&gold,alt&gold
                ff,af=full-gold,alt-gold
                s=totals.setdefault(flag,Counter())
                for key,val in [('tp_recovered',at-ft),('tp_lost',ft-at),('fp_added',af-ff),('fp_removed',ff-af)]:
                    s[key]+=sum(val.values())
        report[group]=totals
    return report
if __name__=='__main__':
    from pathlib import Path
    replay=json.loads(Path(__file__).with_name('results.json').read_text())
    print(json.dumps(main(replay),sort_keys=True,separators=(',',':')))
