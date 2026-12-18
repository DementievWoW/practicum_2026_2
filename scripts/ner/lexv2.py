"""Controlled LexTCN ablations. Training reads only the pinned synthetic train."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import cycle_bert
import cycle_lex
import tcn
from lex_features import encode
from lex_run import benchmark, metrics

BASE = Path(__file__).resolve().parents[2] / 'experiments/ner'
OUT = BASE/'lexv2'
DATA = BASE/'cycle/data'
LABELS = list(json.loads((DATA/'labels.json').read_text()).values())
MODES = ('base','sparse','dense','random','semantic','attention','small','medium')


def build(mode, vectors=None):
    model=cycle_lex.make_model(70)
    if mode=='sparse':
        for layer,d in zip(model.convs,(1,4,16,42),strict=True):
            layer.dilation=layer.padding=(d,)
    elif mode in ('dense','attention'):
        for d in (16,32):
            model.convs.append(nn.Conv1d(64,64,3,groups=64,padding=d,dilation=d))
            model.mix.append(nn.Linear(64,64))
        if mode=='attention':
            model.attn=nn.MultiheadAttention(64,4,batch_first=True)
    elif mode in ('random','semantic'):
        model.proj=nn.Linear(32,64,bias=False)
        model.static=nn.Embedding.from_pretrained(vectors,freeze=True,padding_idx=0)
    return model


def forward(model,x,c):
    mask=x.ne(0).any(-1,keepdim=True)
    z=model.cnn(model.char(c.flatten(0,1)).transpose(1,2)).relu().amax(-1)
    h=model.first(torch.cat((model.table(x).flatten(2),z.reshape(*x.shape[:2],-1)),dim=-1))
    if hasattr(model,'static'):
        h=h+model.proj(model.static(x[:,:,0]))
    h=h*mask
    for conv,mix in zip(model.convs,model.mix,strict=True):
        h=(h+mix(F.gelu(conv(h.transpose(1,2)).transpose(1,2))))*mask
    if hasattr(model,'attn'):
        h=h+model.attn(h,h,h,key_padding_mask=~mask.squeeze(-1),need_weights=False)[0]
    return model.out(h)


def static_vectors(words):
    from transformers import AutoModel
    repo,options=cycle_bert._options('tiny2')
    tok=cycle_bert._tokenizer('tiny2')
    embeddings=AutoModel.from_pretrained(repo,use_safetensors=True,**options).get_input_embeddings().weight.detach()
    # Keep one frequent word per hash bucket. Only the original train determines vocabulary.
    matrix=torch.zeros(8192,embeddings.shape[1])
    for index,counts in words.items():
        ids=tok(counts.most_common(1)[0][0],add_special_tokens=False).input_ids
        if ids:
            matrix[index]=embeddings[ids].mean(0)
    valid=matrix.abs().sum(1)>0
    torch.manual_seed(42)
    matrix[valid]-=matrix[valid].mean(0)
    basis=torch.pca_lowrank(matrix[valid],q=32,center=False)[2]
    vectors=F.normalize(matrix@basis)*4
    shuffled=vectors.clone()
    shuffled[valid]=vectors[valid][torch.randperm(int(valid.sum()))]
    return {'semantic':vectors,'random':shuffled}


def train(modes,device,seed):
    raw=(DATA/'train.jsonl').read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    assert sha==json.loads((DATA/'manifest.json').read_text())['splits']['train']['sha256']
    rows=list(map(json.loads,raw.splitlines()))
    random.Random(42).shuffle(rows)
    classes={k:i for i,k in enumerate(LABELS)}
    items=[]
    words={}
    for row in rows:
        x,c,y=cycle_lex.item(row,classes)
        items.append((x,c,y))
        if set(modes)&{'semantic','random'}:
            for m,idx in zip(tcn_words(row['text']),x[:,0].tolist(),strict=True):
                if m.isalpha():
                    words.setdefault(idx,Counter())[m.lower()]+=1
    embeddings=static_vectors(words) if words else {}
    batches={}
    for mode in modes:
        path=OUT/f'{mode}-{seed}.pt'
        if path.exists():
            raise FileExistsError(path)
        n={'small':5000,'medium':15000}.get(mode,len(rows))
        if n not in batches:
            order=sorted(range(n),key=lambda i:len(items[i][-1]))
            batches[n]=[]
            for start in range(0,n,128):
                cols=zip(*(items[i] for i in order[start:start+128]),strict=True)
                batches[n].append([pad_sequence(t,batch_first=True,padding_value=-100 if j==2 else 0).to(device) for j,t in enumerate(cols)])
        torch.manual_seed(seed)
        model=build(mode,embeddings.get(mode)).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
        rng=random.Random(seed)
        steps=0
        losses=[]
        while steps<3066:
            total=0
            indices=list(range(len(batches[n])))
            rng.shuffle(indices)
            indices=indices[:3066-steps]
            for i in indices:
                x,c,y=batches[n][i]
                optimizer.zero_grad(set_to_none=True)
                loss=F.cross_entropy(forward(model,x,c).transpose(1,2),y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                total+=loss.detach()
            steps+=len(indices)
            losses.append(float(total)/len(indices))
        print(mode,seed,n,steps,losses[-1],flush=True)
        torch.save(dict(state=model.cpu().state_dict(),mode=mode,seed=seed,steps=steps,rows=n,sha=sha,losses=losses),path)


def tcn_words(text):
    import re
    return re.findall(r'\w+|[^\w\s]',text) or ['']


def load(name):
    if name in ('tiny2','scratch'):
        return cycle_bert.load(OUT/'scratch' if name=='scratch' else BASE/'cycle/bert',70,'tiny2')
    saved=torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True)
    model=build(saved['mode'],saved['state'].get('static.weight')).eval()
    model.load_state_dict(saved['state'])
    @torch.inference_mode()
    def predict(text):
        offsets,x,c=encode(text,6)
        tags=forward(model,torch.tensor([x]),torch.tensor([c]))[0].argmax(-1).tolist()
        return {(offsets[a][0],offsets[b-1][1],LABELS[k]) for a,b,k in tcn.spans(tags)}
    return predict


def evaluate(names):
    for name in names:
        predict=load(name)
        result={}
        for key,path in [('dev',DATA/'dev.jsonl'),('mixed',BASE/'cycle/mixed.jsonl'),('hard',BASE/'hard-c4/experiment/held.jsonl'),('holdout',DATA/'holdout.jsonl')]:
            rows=list(map(json.loads,path.read_text().splitlines()))
            if key=='dev':
                random.Random(42).shuffle(rows)
                rows=rows[:1024]
                result['timing']=benchmark(predict,rows)
            preds=[predict(r['text']) for r in rows]
            result[key]={str(n):metrics(rows,preds,LABELS[:n]) for n in (51,70)}
            if key=='hard':
                correct=[p=={(e['start'],e['end'],e['type']) for e in r['entities']} for r,p in zip(rows,preds,strict=True)]
                result['pairs']=sum(a and b for a,b in zip(correct[::2],correct[1::2],strict=True))
        (OUT/f'{name}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(name,result['pairs'],[round(result[k]['70']['macro'],4) for k in ('dev','mixed','hard','holdout')],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['train','eval'])
    p.add_argument('modes',nargs='+')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if args.stage=='train':
        if not set(args.modes)<=set(MODES):
            p.error('Unknown ablation')
        train(args.modes,args.device,args.seed)
    else:
        evaluate(args.modes)
