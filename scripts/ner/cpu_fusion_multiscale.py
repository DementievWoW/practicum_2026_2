"""Train/evaluate the multiscale fusion head on frozen LexTCN features."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

import cpu_flow_bag as pilot
import cpu_fusion as fusion


class MultiScaleFusion(nn.Module):
    """Three parallel dilated convolutions with learned global scale gates."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv1d(3, 8, 3, padding=dilation, dilation=dilation)
            for dilation in (1, 2, 4)
        )
        self.gate_logits = nn.Parameter(torch.zeros(3))
        self.mix = nn.Sequential(nn.Linear(10, 8), nn.SiLU(), nn.Linear(8, 1))

    def forward(self, data):
        p, rule, prob = data.unbind(-1)
        n, length, tags = p.shape
        signals = torch.stack((p, rule, prob), -1).permute(0, 2, 3, 1).reshape(n * tags, 3, length)
        scales = torch.stack([F.silu(branch(signals)) for branch in self.branches], 0)
        hidden = (scales * self.gate_logits.softmax(0).view(3, 1, 1, 1)).sum(0)
        hidden = hidden.view(n, tags, 8, length).permute(0, 3, 1, 2)
        side = torch.stack((rule, prob), -1)
        correction = self.mix(torch.cat((hidden, side), -1)).squeeze(-1)
        return p.clamp_min(1e-8).log() + correction


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def regenerate_fit(work, fit_path):
    groups, held = pilot.split_train(pilot.load('train'))
    train_rows = [row for group in groups for row in group]
    train_families = {row['family'] for row in train_rows}
    held_families = {row['family'] for row in held}
    dev_families = {row['family'] for row in pilot.load('sol24')}
    if train_families & held_families or (train_families | held_families) & dev_families:
        raise ValueError('Train/calibration family overlaps Sol24 dev or each other')
    baseline = json.loads((pilot.SOL.parents[3] / 'research/post074-architecture/cpu-flow-pilot.json').read_bytes())
    models = []
    for seed in pilot.SEEDS:
        name = f'full-{seed}'
        if pilot.sha(Path(work) / f'{name}.pt') != baseline['train']['models'][name]:
            raise ValueError(f'Encoder SHA mismatch: {name}')
        models.append(pilot.restore(Path(work), name))
    lr_model, _ = fusion.train_lr(train_rows)
    vectors, _ = fusion.prepare(held, models, lr_model)
    labels = [pilot.cycle_lex.item(row, pilot.CLASSES)[2] for row in held]
    expected = [(torch.nn.utils.rnn.pad_sequence([vectors[i] for i in batch], batch_first=True),
                 torch.nn.utils.rnn.pad_sequence([labels[i] for i in batch], batch_first=True,
                                                 padding_value=-100))
                for batch in pilot.batches([len(y) for y in labels], range(len(held)), 16)]
    return expected, {'train_docs': len(train_rows), 'fit_docs': len(held),
                      'train_families': len(train_families), 'fit_families': len(held_families),
                      'sol24_families': len(dev_families), 'fit_sha256': sha256(Path(fit_path))}


def verify_fit(work, fit_path):
    expected, meta = regenerate_fit(work, fit_path)
    actual = torch.load(fit_path, map_location='cpu', weights_only=True)
    if len(actual) != len(expected):
        raise ValueError('fit.pt batch count differs from deterministic regeneration')
    for batch_index, ((got_x, got_y), (want_x, want_y)) in enumerate(zip(actual, expected, strict=True)):
        if not torch.equal(got_y, want_y) or not torch.equal(got_x, want_x):
            raise ValueError(f'fit.pt differs from regeneration at batch {batch_index}')
    return meta


def fit(job):
    folder, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    head = MultiScaleFusion()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01)
    packed = torch.load(folder / 'fit.pt', map_location='cpu', weights_only=True)
    for epoch in range(6):
        generator = torch.Generator().manual_seed(seed + epoch)
        for index in torch.randperm(len(packed), generator=generator):
            x, y = packed[int(index)]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x).transpose(1, 2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    name = f'multiscale-{seed}'
    torch.save(head.state_dict(), folder / f'{name}.pt')
    return name


def load_heads(paths):
    heads = {}
    for path in paths:
        path = Path(path)
        mode = path.stem.rsplit('-', 1)[0]
        if mode not in (*fusion.MODES, 'multiscale'):
            raise ValueError(f'Unexpected checkpoint name: {path.name}')
        head = (MultiScaleFusion() if mode == 'multiscale' else fusion.Fusion(mode)).eval()
        head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        heads[path.stem] = head
    if not heads:
        raise ValueError('At least one multiscale checkpoint is required')
    return heads


@torch.inference_mode()
def evaluate_splits(work, checkpoint_paths):
    baseline = json.loads((pilot.SOL.parents[3] / 'research/post074-architecture/cpu-flow-pilot.json').read_bytes())
    prior_fusion_path = pilot.SOL.parents[3] / 'research/post074-architecture/cpu-fusion-pilot.json'
    prior_fusion = json.loads(prior_fusion_path.read_bytes())
    models = []
    for seed in pilot.SEEDS:
        name = f'full-{seed}'
        expected = baseline['train']['models'][name]
        if pilot.sha(Path(work) / f'{name}.pt') != expected:
            raise ValueError(f'Encoder SHA mismatch: {name}')
        models.append(pilot.restore(Path(work), name))
    lr_model, _ = fusion.train_lr([row for group in pilot.split_train(pilot.load('train'))[0] for row in group])
    heads = load_heads(checkpoint_paths)
    report = {'scope': 'frozen full4; heads only; CPU dev scoring', 'heads': {}, 'splits': {},
              'baseline_fusion_report_sha256': sha256(prior_fusion_path), 'comparison': {}}
    for name, head in heads.items():
        checkpoint = next(Path(p) for p in checkpoint_paths if Path(p).stem == name)
        report['heads'][name] = {'sha256': sha256(checkpoint)}
        if isinstance(head, MultiScaleFusion):
            report['heads'][name]['gate_softmax'] = head.gate_logits.softmax(0).tolist()
    for split in ('sol24', 'c200'):
        rows = pilot.load(split)
        result = fusion.evaluate(rows, models, lr_model, heads)
        expected_q = baseline['splits'][split]['full4']['Q']
        if abs(result['results']['full4']['Q'] - expected_q) > 1e-10:
            raise ValueError(f'full4 baseline mismatch on {split}')
        report['splits'][split] = result
        report['comparison'][split] = dict(prior_fusion['splits'][split]['results'])
        report['comparison'][split].update(result['results'])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--checkpoints', type=Path, nargs='+')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('Report path must be unused')
    if args.train == bool(args.checkpoints):
        parser.error('Choose either --train or --checkpoints')
    torch.set_num_threads(1)
    started = perf_counter()
    fit_meta = verify_fit(args.work, args.fit)
    if args.train:
        if args.fit.name != 'fit.pt' or any((args.fit.parent / f'multiscale-{seed}.pt').exists() for seed in (42, 137)):
            parser.error('Expected fit.pt and unused multiscale checkpoint paths')
        names = [fit((args.fit.parent, seed)) for seed in (42, 137)]
        args.checkpoints = [args.fit.parent / f'{name}.pt' for name in names]
    result = evaluate_splits(args.work, args.checkpoints)
    result['scoring_s'] = perf_counter() - started
    result['verified_fit'] = fit_meta
    with args.report.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
