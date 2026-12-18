"""Calibrate the fixed B-series, then measure independent synthetic controls."""

import argparse
import json
import time
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median

import none_run as n
import scraber80 as s
import torch

OUT = n.OUT.parent / 'balance'


def score(text, foundation, model, apply_offsets):
    pool = foundation.propose(text)
    if not pool:
        return {}
    ab = sorted(pool)
    logits = model(n.matrix(s.s.features(text, interval, pool) for interval in ab))
    entity, kind, start, end, _quality = logits
    best, types = kind.softmax(-1).max(-1)
    # Quality predicts the input interval's IoU, not the corrected interval's IoU.
    # Keep it out of both scores so that the offset ablation has the same weights.
    confidence = entity.sigmoid() * best
    if apply_offsets:
        ab = [(a + da - 2, b + db - 2) for (a, b), da, db in
              zip(ab, start.argmax(-1).tolist(), end.argmax(-1).tolist(), strict=True)]
    result = {}
    for (a, b), p, k in zip(ab, confidence.tolist(), types.tolist(), strict=True):
        if 0 <= a < b <= len(text):
            key = a, b, n.TYPES[k]
            result[key] = max(p, result.get(key, 0.))
    return result


def calibrate(rows, predictions, labels):
    meters = {threshold: s.Metrics(labels) for threshold in s.GRID}
    for row, scores in zip(rows, predictions, strict=True):
        for threshold, meter in meters.items():
            meter.add(row, s.s.wis(scores, threshold))
    def key(item):
        threshold, meter = item
        m = meter.report()
        return m['Q'] - .05 * m['FP'] / m['documents'], m['exact_f1'], threshold
    return max(meters.items(), key=key)[0]


def verify_inputs(cal, final):
    expected = s.load(n.BASE).metadata['inputs']['train']
    if s.file_hash(s.STRICT) != expected['sha256']:
        raise ValueError('Training source changed')
    seen = set(expected['normalized_text_hashes'])
    family = set()
    for rows in (cal, final):
        keys = {s.text_hash(r['text']) for r in rows}
        families = {r['family_id'] if 'family_id' in r else r['template_id'] for r in rows}
        if len(keys) != len(rows) or seen & keys or family & families:
            raise ValueError('Evaluation split overlap')
        seen.update(keys)
        family.update(families)
        if {e['type'] for r in rows for e in r['entities']} != set(n.TYPES):
            raise ValueError('Evaluation split lacks a type')
        for r in rows:
            s.project(r, n.TYPES, n.ALL)
            ends = 0
            for e in sorted(r['entities'], key=lambda e: (e['start'], e['end'])):
                if e['start'] < ends:
                    raise ValueError('Overlapping or repeated gold intervals')
                ends = e['end']
    return expected['selected_sha256']


def measure(rows, predict, labels):
    meter = s.Metrics(labels)
    times = []
    for row in rows[:8]:
        predict(row['text'])
    for row in rows:
        started = time.perf_counter_ns()
        spans = predict(row['text'])
        times.append((time.perf_counter_ns() - started)/1e6)
        meter.add(row, spans)
    return {**meter.report(), 'p50_ms': median(times),
            'p95_ms': sorted(times)[(95*len(times)+99)//100-1],
            'docs_s':1000*len(times)/sum(times)}


def restricted(scores, labels):
    return {k:v for k,v in scores.items() if k[2] in labels}


def candidate_audit(rows, foundation):
    hit = Counter()
    for r in rows:
        pool = foundation.propose(r['text'])
        for a,b,k in s.s.gold_set(r):
            hit['gold'] += 1
            hit['exact_interval'] += (a,b) in pool
            hit['repairable_interval'] += any(max(abs(x-a),abs(y-b)) <= 2 for x,y in pool)
            hit['exact_typed'] += k in pool.get((a,b), ())
    return dict(hit)


def main():
    from balance_train import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--pilot', action='store_true', help='Add frozen pilot CRF proposals')
    args = parser.parse_args()
    cal_path, final_path = OUT/'calibration.jsonl', OUT/'final.jsonl'
    cal, final = n.rows(cal_path), n.rows(final_path)
    for row in cal + final:
        for entity in row['entities']:
            if 'type' not in entity:
                entity['type'] = entity['label']
    train_sha = verify_inputs(cal, final)
    torch.set_num_threads(1)
    foundation = s.Foundation()
    pilot_sha = None
    if args.pilot:
        from lex_run import Lex
        from lex_speed import compact

        pilot = Lex(8).eval()
        path = s.ROOT/'experiments/ner/lex-pilot/E8.pt'
        pilot_sha = s.file_hash(path)
        if pilot_sha != '5bf9cc3e19778e22ea447872b84b1b046a017c205a69ff8ebe1397c5d1ffa11a':
            raise ValueError('Unverified pilot CRF')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        pilot.load_state_dict(saved['weights'])
        foundation.crf = compact(pilot)[0]
    baseline = {'rules':{}, 'previous-retype':{}}
    previous = s.load(n.BASE)
    final51 = [s.project(r,n.LABELS,n.ALL) for r in final]
    baseline['rules'] = measure(final51, foundation.raw, n.LABELS)
    baseline['previous-retype'] = measure(final51, partial(previous.predict, mode='retype'), n.LABELS)
    report = {'sources':candidate_audit(final,foundation),'baseline51':baseline,'models':{},
              'train_sha':train_sha, 'calibration_sha':s.file_hash(cal_path), 'final_sha':s.file_hash(final_path),
              'pilot_sha':pilot_sha}
    for path in args.checkpoints:
        model, meta = load_checkpoint(path)
        model.cpu().eval()
        if meta['train'] != train_sha or meta['types'] != n.TYPES:
            raise ValueError('Model has unexpected train split')
        arm = meta['arm']
        if arm in report['models']:
            raise ValueError(f'Duplicate arm: {arm}')
        config = {'sha256':s.file_hash(path),'results':{}}
        with torch.inference_mode():
            cached = [score(r['text'],foundation,model,False) for r in cal]
            for scope, labels, cal_rows, final_rows in (
                ('70',n.TYPES,cal,final),
                ('51',n.LABELS,[s.project(r,n.LABELS,n.ALL) for r in cal],final51),
            ):
                inventory = set(labels)
                threshold = calibrate(cal_rows,[restricted(p,inventory) for p in cached],labels)
                for offsets in (False,True):
                    def predict(text, offsets=offsets, inventory=inventory, threshold=threshold, model=model):
                        return s.s.wis(restricted(score(text,foundation,model,offsets),inventory),threshold)
                    key = f'{scope}-{int(offsets)}'
                    config['results'][key] = {'threshold':threshold,**measure(final_rows,predict,labels)}
            print(arm, {k:round(v['Q'],4) for k,v in config['results'].items()},flush=True)
        report['models'][arm] = config
    path = OUT/('pilot-report-by-arm.json' if args.pilot else 'report-by-arm.json')
    with path.open('x') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)


if __name__ == '__main__':
    main()
