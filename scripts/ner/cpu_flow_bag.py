"""CPU-only LexTCN bagging and conditional one-step residual flow pilot."""

import argparse
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import cpu90_compare as cc
from cpu90_runtime import available_cpus
import cycle_lex
import lexv2
import tcn


SOL = lexv2.BASE / 'ml_scraber/cpu90-23'
INPUTS = {
    'train': (SOL/'train.jsonl', 'eb7e20db518669520ab5b5906000fd659db47367e03b2f196dc13ce747d25aff'),
    'sol24': (SOL/'dev.jsonl', '067844a5979ba29ddc9861089543e06dda3a70dfc51a4f3fbf8e2d39e9053818'),
    'c200': (SOL.parent/'c200/dev.jsonl', 'd7d2f5ce5ab09d5572ce7fa72006535e9eb659480ea95f086f2804c4217acd59'),
}
LABELS = lexv2.LABELS[:51]
CLASSES = {k: i for i, k in enumerate(LABELS)}
SIZE = len(LABELS)*2 + 1
SEEDS = (42, 137, 431, 811)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(split):
    path, digest = INPUTS[split]
    if sha(path) != digest:
        raise ValueError(f'Changed split: {split}')
    with path.open() as stream:
        return list(map(json.loads, stream))


def split_train(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['family']].append(row)
    keys = sorted(grouped)
    random.Random(47).shuffle(keys)
    return [grouped[k] for k in keys[60:]], [row for k in keys[:60] for row in grouped[k]]


def network():
    model = lexv2.build('sparse')
    model.out = nn.Linear(model.out.in_features, SIZE)
    return model


def batches(lengths, indices, limit=64):
    order = sorted(indices, key=lengths.__getitem__)
    return [order[i:i+limit] for i in range(0, len(order), limit)]


def train_member(job):
    seed, bag, work = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    groups, _ = split_train(load('train'))
    selected = rng.choices(range(len(groups)), k=len(groups)) if bag else range(len(groups))
    rows = [r for i in selected for r in groups[i]]
    items = [cycle_lex.item(row, CLASSES) for row in rows]
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    order = list(range(len(items)))
    rng.shuffle(order)
    chunks = batches([len(y) for _, _, y in items], order)
    for _ in range(3):
        rng.shuffle(chunks)
        for batch in chunks:
            x, c, y = [pad_sequence(col, batch_first=True, padding_value=-100 if j == 2 else 0)
                       for j, col in enumerate(zip(*(items[i] for i in batch), strict=True))]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(lexv2.forward(net, x, c).transpose(1, 2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    name = f'{"bag" if bag else "full"}-{seed}'
    torch.save(net.state_dict(), work / f'{name}.pt')
    return name, len(set(selected))


def restore(work, name):
    net = network()
    net.load_state_dict(torch.load(work / f'{name}.pt', map_location='cpu', weights_only=True))
    return net.eval()


@torch.no_grad()
def probabilities(models, items):
    output = [None] * len(items)
    for batch in batches([len(item[0]) for item in items], range(len(items))):
        x, c = [pad_sequence([items[i][j] for i in batch], batch_first=True) for j in (0, 1)]
        pred = torch.stack([lexv2.forward(m, x, c).softmax(-1) for m in models])
        for j, i in enumerate(batch):
            output[i] = pred[:, j, :len(items[i][0])].clone()
    return output


class Refiner(nn.Module):
    """Predict a velocity in BIO probability space, conditioned on the ensemble."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(2*SIZE + 2, 48)
        self.local = nn.Conv1d(48, 48, 3, padding=1, groups=48)
        self.out = nn.Linear(48, SIZE)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.out.weight)

    def forward(self, z, r, t, p, mask):
        shape = (*z.shape[:2], 1)
        h = self.project(torch.cat((z, p, r.expand(shape), t.expand(shape)), -1))
        h = F.silu(h) * mask
        return self.out(h + self.local(h.transpose(1, 2)).transpose(1, 2)) * mask


def objective(head, p, y, mode):
    mask = (y != -100).unsqueeze(-1)
    gold = F.one_hot(y.clamp_min(0), SIZE).float() * mask
    times = torch.rand(2, len(p), 1, 1).sort(0).values
    r, t = times.unbind()
    # Reverse a short interpolation from noisy model probabilities to gold.
    # This is conditional refinement, not unconditional image generation.
    if mode == 'direct':
        r, t = torch.zeros_like(r), torch.ones_like(t)
        velocity = p - gold
    else:
        velocity = p + .02 * torch.randn_like(p) - gold
        if mode == 'flow':
            r = t
        elif mode == 'meanflow':
            r = torch.where(torch.rand_like(r) < .25, t, r)
        else:
            raise ValueError(mode)
    z = gold + t * velocity
    if mode == 'meanflow':
        # d/dt follows z(t), keeping r and the deployed conditioning fixed.
        u, du = torch.func.jvp(lambda state, time: head(state, r, time, p, mask),
                               (z, t), (velocity, torch.ones_like(t)))
        target = (velocity - (t-r) * du).detach()
    else:
        u = head(z, r, t, p, mask)
        target = velocity
    return ((u-target).square() * mask).sum() / mask.sum().clamp_min(1)


def refine(head, p, mask, mode):
    t = p.new_ones((len(p), 1, 1))
    r = t if mode == 'flow' else torch.zeros_like(t)
    return p - head(p, r, t, p, mask)


def train_head(job):
    mode, seed, folder = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    packed = torch.load(folder / 'fit.pt', weights_only=True, map_location='cpu')
    head = Refiner()
    opt = torch.optim.AdamW(head.parameters(), lr=.003)
    losses = []
    for epoch in range(8):
        total = 0.
        for i in torch.randperm(len(packed), generator=torch.Generator().manual_seed(seed+epoch)).tolist():
            opt.zero_grad(set_to_none=True)
            loss = objective(head, *packed[i], mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        losses.append(total / len(packed))
    name = f'{mode}-{seed}'
    torch.save(head.state_dict(), folder / f'{name}.pt')
    return name, losses


def scores(rows, answers, reference):
    gold, families = {}, {}
    for row in rows:
        uid = row['id']
        families[uid] = row.get('family', row.get('family_id'))
        gold[uid, 0] = cc._entities(row, len(row['text']), False, False, CLASSES, 'gold')
    if len(gold) != len(rows) or None in families.values():
        raise ValueError('Missing family or duplicate ID')
    report, mat, fam = cc._tallies(gold, [reference, answers], families, False)
    q0, q = cc._quality(mat.sum(0))
    draws = cc._draws(cc._by_family(mat, fam), 2000, np.random.default_rng(42))
    return dict(Q=float(q), delta_vs_reference=float(q-q0), **report['counts']['candidate'],
                lost=report['counts']['lostTP'], gained=report['counts']['gainedTP'],
                ci=cc._intervals(draws)['ci95']['delta'])


@torch.no_grad()
def evaluate_split(rows, models, heads):
    encoded = [lexv2.encode(row['text'], 6) for row in rows]
    items = [(torch.tensor(x), torch.tensor(c)) for _, x, c in encoded]
    probs = probabilities(models, items)
    answers = defaultdict(dict)
    for batch in batches([len(x) for x, _ in items], range(len(rows))):
        stack = pad_sequence([probs[i].transpose(0, 1) for i in batch], batch_first=True)
        full, bag = stack.chunk(2, dim=2)
        bag_mean = bag.mean(2)
        variants = {'full4': full.mean(2), 'bag4': bag_mean, 'all8': stack.mean(2)}
        for j, seed in enumerate(SEEDS):
            variants[f'full-{seed}'] = full[:, :, j]
            variants[f'bag-{seed}'] = bag[:, :, j]
        mask = bag_mean.sum(-1, keepdim=True) > 0
        for name, head in heads.items():
            variants[name] = refine(head, bag_mean, mask, name.split('-')[0])
        for name, pred in variants.items():
            for idx, tags in zip(batch, pred.argmax(-1).tolist(), strict=True):
                offsets = encoded[idx][0]
                spans = defaultdict(list)
                for a, b, k in sorted(tcn.spans(tags[:len(offsets)])):
                    spans[LABELS[k]].append((offsets[a][0], offsets[b-1][1]))
                answers[name][rows[idx]['id'], 0] = spans
    results = {}
    for name, pred in answers.items():
        ref = 'bag4' if name in heads else 'full4'
        results[name] = dict(reference=ref, **scores(rows, pred, answers[ref]))
    return results


def evaluate(work, report, workers):
    log = json.loads((work/'training.json').read_bytes())
    if log['labels'] != LABELS or any(sha(work/f'{k}.pt') != v for k,v in log['models'].items()):
        raise ValueError('Wrong checkpoints')
    models = [restore(work, f'{arm}-{seed}') for arm in ('full', 'bag') for seed in SEEDS]
    train = load('train')
    _, calib = split_train(train)
    samples = [cycle_lex.item(row, CLASSES) for row in calib]
    p = probabilities(models[4:], samples)
    packed = [(pad_sequence([p[i].mean(0) for i in batch], batch_first=True),
               pad_sequence([samples[i][2] for i in batch], batch_first=True, padding_value=-100))
              for batch in batches([len(y) for _,_,y in samples], range(len(samples)))]
    folder = work / report.stem
    folder.mkdir()
    torch.save(packed, folder/'fit.pt')
    jobs = [(m, s, folder) for m in ('direct', 'flow', 'meanflow') for s in SEEDS[:3]]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        losses = dict(pool.map(train_head, jobs))
    heads = {}
    for name in losses:
        head = Refiner()
        head.load_state_dict(torch.load(folder/f'{name}.pt', map_location='cpu', weights_only=True))
        heads[name] = head.eval()
    result = dict(scope='CPU LexTCN standalone, not full 46a. Synthetic dev only.', train=log,
                  refinement='2400 reserved train docs; conditional BIO flow, one deterministic step',
                  source_sha=sha(Path(__file__)), torch=str(torch.__version__), losses=losses,
                  parameters=sum(p.numel() for p in head.parameters()), splits={})
    original = {r['text'] for r in train}
    for split in ('sol24', 'c200'):
        rows = load(split)
        if original & {r['text'] for r in rows}:
            raise ValueError('Exact training overlap')
        result['splits'][split] = evaluate_split(rows, models, heads)
        print(split, {k:round(m['Q'], 5) for k,m in result['splits'][split].items()}, flush=True)
    with report.open('x') as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train', 'evaluate'])
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if set(CLASSES) != set(cc.scorer.load_classes(cc.CLASSES)):
        raise ValueError('Class mapping changed')
    torch.set_num_threads(1)
    workers = min(available_cpus(), args.workers, 8)
    if args.stage == 'train':
        args.work.mkdir()
        jobs = [(s, bag, args.work) for s in SEEDS for bag in (False, True)]
        started = perf_counter()
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            members = dict(pool.map(train_member, jobs))
        log = dict(workers=workers, seconds=perf_counter()-started, unique_families=members,
                   models={n: sha(args.work / f'{n}.pt') for n in members}, labels=LABELS,
                   data={k: digest for k, (_,digest) in INPUTS.items()})
        (args.work / 'training.json').write_text(json.dumps(log, ensure_ascii=False))
        print(members, log['seconds'])
    else:
        if not args.report or args.report.exists():
            parser.error('Specify a new --report file')
        evaluate(args.work, args.report, workers)


if __name__ == '__main__':
    main()
