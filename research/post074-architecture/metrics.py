"""Metrics depend on the independent registry and observed predictions only."""
from collections import Counter
from source import score, CLASSES

def reference_rotate(box, size, angle):
    x,y,r,b=box
    corners=[(a,c) for a in (x,r-1) for c in (y,b-1)]
    w,h=size
    for _ in range(angle//90):
        corners=[(h-1-v,u) for u,v in corners]
        w,h=h,w
    xs,ys=zip(*corners)
    return min(xs), min(ys), max(xs)+1, max(ys)+1

def connections(page, pairs):
    truth=Counter((k,l,v) for _,k,l,v,_ in page.gold)
    assert len(truth)==len(page.gold)==len(set(l for k,l,v in truth))
    assert len({v for k,l,v in truth})==len(truth)
    pred=Counter(pairs)
    right=truth & pred
    return right, pred-right, truth-right

def count(data):
    return sum(data.values())

def summarize(records, method):
    gt,answers={},{}
    stats=Counter()
    for rec in records:
        page,outputs=rec
        gt[page.id]=[(k,v) for _,k,l,v,_ in page.gold]
        out=outputs[method]
        answers[page.id]=out['answers']
        matched,wrong,missed=connections(page,out['pairs'])
        stats.update(tp=count(matched), fp=count(wrong), fn=count(missed),
                     empty=sum(l in page.empty for k,l,v in out['pairs']),
                     empty_page=len(out['answers']) if not page.gold else 0,
                     **out['trace'])
        for base in ('46a','mono'):
            original,errors,_=connections(page,outputs[base]['pairs'])
            stats[base+'_gain']+=count(matched-original)
            stats[base+'_loss']+=count(original-matched)
            stats[base+'_new_fp']+=count(wrong-errors)
            stats[base+'_new_empty']+=sum(l in page.empty for k,l,v in (wrong-errors).elements())
            stats[base+'_clean_loss']+=int(page.case=='clean')*count(original-matched)
    assert len(gt)==len(records)
    q,per=score.evaluate(gt,answers,CLASSES,lambda e,key:e['bbox'],score.iou_box)
    tp,fp,fn=[sum(v[i] for v in per.values()) for i in range(3)]
    assert tp+fn==stats['tp']+stats['fn'] and tp+fp==sum(map(len,answers.values()))
    return dict(pages=len(gt), q_percent=round(100*q,6) if tp+fn else None,
                ent_tp=tp,ent_fp=fp,ent_fn=fn,**stats)
