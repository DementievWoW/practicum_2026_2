"""CPU stacking: fit rule reliability on encoder families, fusion on disjoint families."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import cpu_flow_bag as pilot
from cpu90_genesis.candidates import propose
import pii_rules


MODES = ('early', 'early+lr', 'late', 'late+lr')


def proposals(text):
    rules = {(c.start, c.end, c.type): c for c in pii_rules.scan(text) if c.type in pilot.CLASSES}
    for c in propose(text, rules):
        value = text[c.start:c.end]
        rule = rules.get(c.key)
        yield c.key, [c.context, c.shape, c.negative, int(c.base), int(bool(rule and rule.publish)),
                      int(bool(rule and rule.checksum == 'pass')), int(bool(rule and rule.checksum == 'fail')),
                      np.log1p(len(value)), sum(map(str.isdigit, value))/len(value),
                      sum(map(str.isalpha, value))/len(value)]


def train_lr(rows):
    x, y = [], []
    for row in rows:
        gold = {(e['start'], e['end'], e['type']) for e in row['entities']}
        for key, features in proposals(row['text']):
            x.append(features)
            y.append(int(key in gold))
    model = LogisticRegression(max_iter=500).fit(x, y)
    return model, dict(n=len(y), correct=sum(y), weights=model.coef_[0].tolist(), bias=float(model.intercept_[0]))


def hints(text, offsets, model):
    # One row per token, one column per BIO tag. Retain competing types.
    out = torch.zeros(len(offsets), pilot.SIZE, 2)
    options = list(proposals(text))
    if options:
        prob = model.predict_proba([f for _, f in options])[:, 1]
        for ((a, b, label), _), score in zip(options, prob, strict=True):
            tag = 1 + 2 * pilot.CLASSES[label]
            for i, (start, end) in enumerate(offsets):
                if start < b and a < end:
                    out[i, tag, 0] = 1
                    out[i, tag, 1] = max(score, out[i, tag, 1].item())
                    tag = 2 + 2 * pilot.CLASSES[label]
    return out


class Fusion(nn.Module):
    """Shared correction across tags, not a document-specific lookup table."""
    def __init__(self, mode):
        super().__init__()
        self.early = mode.startswith('early')
        self.lr = mode.endswith('+lr')
        self.context = nn.Conv1d(3, 8, 3, padding=1)
        self.mix = nn.Sequential(nn.Linear(10, 8), nn.SiLU(), nn.Linear(8, 1))

    def forward(self, data):
        p, rule, prob = data.unbind(-1)
        side = torch.stack((rule, prob if self.lr else torch.zeros_like(prob)), -1)
        zeros = torch.zeros_like(side)
        inputs = torch.cat((p.unsqueeze(-1), side if self.early else zeros), -1)
        n, length, tags, _ = inputs.shape
        hidden = self.context(inputs.permute(0, 2, 3, 1).reshape(n*tags, 3, length))
        hidden = F.silu(hidden.view(n, tags, 8, length).permute(0, 3, 1, 2))
        correction = self.mix(torch.cat((hidden, zeros if self.early else side), -1))
        return p.clamp_min(1e-8).log() + correction.squeeze(-1)


def prepare(rows, models, model):
    encoded = [pilot.lexv2.encode(row['text'], 6) for row in rows]
    probs = pilot.probabilities(models, [(torch.tensor(x), torch.tensor(c)) for _, x, c in encoded])
    vectors = [torch.cat((p.mean(0).unsqueeze(-1), hints(row['text'], offsets, model)), -1)
               for p, row, (offsets, _, _) in zip(probs, rows, encoded, strict=True)]
    return vectors, [e[0] for e in encoded]


def fit(job):
    folder, mode, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    head = Fusion(mode)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01)
    data = torch.load(folder/'fit.pt', map_location='cpu', weights_only=True)
    for epoch in range(6):
        for idx in torch.randperm(len(data), generator=torch.Generator().manual_seed(seed+epoch)):
            x, y = data[int(idx)]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x).transpose(1, 2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    name = f'{mode}-{seed}'
    torch.save(head.state_dict(), folder/f'{name}.pt')
    return name


@torch.inference_mode()
def evaluate(rows, models, lr, heads):
    started = perf_counter()
    vectors, offsets = prepare(rows, models, lr)
    prep_time = perf_counter() - started
    batches = pilot.batches(list(map(len, vectors)), range(len(rows)), 16)
    results = {}
    for name, head in [('full4', None), *heads.items()]:
        predictions = {}
        seconds = 0.
        for batch in batches:
            x = pad_sequence([vectors[i] for i in batch], batch_first=True)
            start = perf_counter()
            tags = (head(x) if head else x[..., 0]).argmax(-1).tolist()
            seconds += perf_counter() - start
            for i, seq in zip(batch, tags, strict=True):
                spans = {}
                loc = offsets[i]
                for a, b, k in sorted(pilot.tcn.spans(seq[:len(loc)])):
                    spans.setdefault(pilot.LABELS[k], []).append((loc[a][0], loc[b-1][1]))
                predictions[rows[i]['id'], 0] = spans
        if head is None:
            base = predictions
        results[name] = dict(**pilot.scores(rows, predictions, base), batch_head_ms_per_doc=seconds*1000/len(rows))
    return dict(prep_s=prep_time, results=results)


def run(work, dest, workers):
    baseline = json.loads((pilot.SOL.parents[3]/'research/post074-architecture/cpu-flow-pilot.json').read_bytes())
    models = []
    for seed in pilot.SEEDS:
        name = f'full-{seed}'
        if pilot.sha(work/f'{name}.pt') != baseline['train']['models'][name]:
            raise ValueError('Encoder drift')
        models.append(pilot.restore(work, name))
    groups, held = pilot.split_train(pilot.load('train'))
    training = [row for group in groups for row in group]
    if {r['family'] for r in training} & {r['family'] for r in held}:
        raise ValueError('Family leakage')
    lr, meta = train_lr(training)
    vectors, _ = prepare(held, models, lr)
    labels = [pilot.cycle_lex.item(row, pilot.CLASSES)[2] for row in held]
    batches = pilot.batches(list(map(len, labels)), range(len(held)), 16)
    packed = [(pad_sequence([vectors[i] for i in batch], batch_first=True),
               pad_sequence([labels[i] for i in batch], batch_first=True, padding_value=-100)) for batch in batches]
    dest.mkdir()
    torch.save(packed, dest/'fit.pt')
    jobs = [(dest, mode, seed) for seed in pilot.SEEDS[:2] for mode in MODES]
    start = perf_counter()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        names = list(pool.map(fit, jobs))
    report = dict(scope='CPU; frozen full4; fusion before/after refiner convolution, not encoder',
                  workers=workers, head_train_s=perf_counter()-start, regression=meta,
                  source_sha=pilot.sha(Path(__file__)), splits={})
    heads = {}
    for name in names:
        head = Fusion(name.split('-')[0])
        head.load_state_dict(torch.load(dest/f'{name}.pt', map_location='cpu', weights_only=True))
        heads[name] = head.eval()
    for split in ('sol24', 'c200'):
        result = evaluate(pilot.load(split), models, lr, heads)
        if abs(result['results']['full4']['Q'] - baseline['splits'][split]['full4']['Q']) > 1e-10:
            raise ValueError('Baseline mismatch')
        report['splits'][split] = result
        print(split, {k: round(v['Q'], 5) for k,v in result['results'].items()}, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8, choices=range(1, 9))
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose an unused report path')
    torch.set_num_threads(1)
    result = run(args.work, args.dest, min(args.workers, pilot.available_cpus()))
    with args.report.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
