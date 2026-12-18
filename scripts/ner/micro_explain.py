"""Local synthetic-demo CLI. Read one document from stdin; emit offsets, not values."""

import json
import re
import sys

import micro_eval as ev
import micro_prepare as prep
import tcn
import torch


def reason(text, entity, pointed_at):
    label, a = entity['type'], entity['start']
    if label not in prep.CUES or pointed_at >= a:
        return None
    pattern = re.compile(prep.CUES[label], re.IGNORECASE)
    left = max(a - 55, *(text.rfind(c, 0, a) + 1 for c in '\n;.'))
    matches = list(pattern.finditer(text, left, a))
    if not matches or matches[-1].start() != pointed_at:
        return None
    cue = matches[-1]
    if re.search(r'\b(?:не|not|no)\b', text[left:a], re.IGNORECASE):
        return None
    return {'start': cue.start(), 'end': cue.end(), 'cue': cue[0],
            'comment': f'Перед значением есть подсказка «{cue[0]}» для класса {label}.'}


@torch.inference_mode()
def predict(model, labels, text):
    if not text.strip():
        return []
    offsets, inputs = ev.features(text, labels, True)
    if len(offsets) > model.pos.num_embeddings:
        raise ValueError('Pilot supports at most 512 tokens')
    logits, ptr = model(*inputs)
    result = []
    for a,b,k in tcn.spans(logits[0].argmax(-1).tolist()):
        entity = {'start': offsets[a][0], 'end': offsets[b-1][1], 'type': labels[k]}
        entity['evidence'] = reason(text, entity, offsets[int(ptr[0,a].argmax())][0])
        result.append(entity)
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    path = prep.OUT/'w128.pt'
    ev.checkpoint_sha(path)
    donor = json.loads((prep.OUT/'results.json').read_text())['selected']['donor']
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    spec = next(m for m in checkpoint['models'] if m['lr']==float(donor.split('-',2)[2]))
    labels = json.loads((prep.OUT/'manifest.json').read_text())['labels']
    print(json.dumps(predict(ev.load(spec),labels,sys.stdin.read()),ensure_ascii=False))
