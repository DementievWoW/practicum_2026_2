from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch
import corpus
from tcn import TCN, collate, spans

torch.set_num_threads(4)
root = Path("experiments/ner")
model = TCN(48).eval()
model.load_state_dict(torch.load(root/"colab-donor.P711Hz/best.pt", weights_only=True, map_location="cpu")["model"])

def diagnose(rows):
    counts = defaultdict(Counter)
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            batch = rows[i:i+32]
            tags = model(*collate([r["text"] for r in batch])).argmax(-1).tolist()
            for row, labels in zip(batch, tags, strict=True):
                gold = {(e["start"],e["end"],corpus.LABELS.index(e["type"])) for e in row["entities"]}
                predicted = spans(labels[:len(row["text"])])
                c = counts[row["language"]]
                c.update(docs=1, gold=len(gold), pred=len(predicted), exact=len(gold & predicted))
                for start,end,label in gold-predicted:
                    overlaps = [(a,b,k) for a,b,k in predicted if a < end and start < b]
                    if not overlaps:
                        c["miss"] += 1
                    elif any((a,b)==(start,end) for a,b,_ in overlaps):
                        c["wrong_label_exact_bounds"] += 1
                    elif any(k==label for _,_,k in overlaps):
                        c["boundary_only"] += 1
                    else:
                        c["boundary_and_label"] += 1
    return {lang: dict(c) | {"f1": 2*c["exact"]/(c["gold"]+c["pred"])} for lang,c in counts.items()}

rng = random.Random(10)
real = {split: [json.loads(line) for line in (root/"bilingual-v1"/f"{split}.jsonl").open()]
        for split in ("train","dev")}
result = {split: diagnose(rng.sample(rows, 1000)) for split, rows in real.items()}

# Preserve the dev RNG stream, varying only the template and value pools.
original_frames = corpus.FRAMES
original_value = corpus.value_for
for old_template in (False, True):
    for old_values in (False, True):
        corpus.FRAMES = {lang: frames[:2]+frames[:2]+frames[4:] for lang,frames in original_frames.items()} if old_template else original_frames
        corpus.value_for = (lambda lang,field,split,rng: original_value(lang,field,0,rng)) if old_values else original_value
        rows = [row for row in corpus.generate(42, {"train":32000,"dev":1000}) if row["split"]=="dev"]
        # On the same seed, the unchanged dev condition must reproduce the original records.
        if not old_template and not old_values:
            assert rows == real["dev"][:1000]
        result[f"counterfactual_train_template_{old_template}_train_values_{old_values}"] = diagnose(rows)
print(json.dumps(result, ensure_ascii=False, indent=2))
