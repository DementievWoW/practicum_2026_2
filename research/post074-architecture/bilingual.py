"""Bilingual feature ablation on compositional synthetic field labels."""
from lab import train,predict,matrix,features,ROLES
import argparse,json,random,re,time
from pathlib import Path
import numpy as np

# Explicit bilingual prior, shared by every split. Includes distractor concepts.
LEX=[
 ('город','города','city','town','municipality'),
 ('банк','банка','bank','credit institution'),
 ('должность','профессия','occupation','job title'),
 ('гражданство','страна','citizenship','country'),
 ('фамилия','фамилии','surname','last name'),
 ('почта','письма','email','mailbox'),
 ('цвет','шрифт','color','font'),
 ('сортировка','порядок','sort','order'),
]
MODS=[('доставки','delivery'),('сотрудника','employee'),('контактный','contact'),
      ('основной','primary'),('новый','new'),('проверенный','verified')]
TEMPLATES={'train':(0,1,2,3),'dev':(4,5),'test':(6,7)}
UNSEEN=[('населенный пункт','settlement'),('кредитная организация','lender'),
        ('профессия работника','designation'),('подданство','nationality'),
        ('родовое имя','family name'),('электронная почта','inbox'),
        ('окраска','hue'),('упорядочение','ordering')]
def dataset(split):
    rows=[]
    for role,terms in enumerate(LEX):
        for lang in (0,1):
            words=([UNSEEN[role][lang]] if split=='challenge' else (terms[:2] if lang==0 else terms[2:]))
            for word in words:
                for t in TEMPLATES['test' if split=='challenge' else split]:
                    for mod in range(len(MODS)):
                        m=MODS[mod][lang]
                        key=[word,m+' '+word,word+' '+m,word+' '+m+' '+m,
                             word+' / '+m,m+' - '+word,
                             word+' ('+m+')',m+': '+word][t]
                        for status in ('value','empty','refusal','metadata'):
                            value=('Вемира' if lang==0 else 'Veloria')
                            label=role if role<6 else 6
                            ctx=''
                            if status=='empty':value='';label=6
                            if status=='refusal':value='не указано' if lang==0 else 'not provided';label=6
                            if status=='metadata':ctx='стиль' if lang==0 else 'display setting';label=6
                            rows.append(dict(key=key,value=value,context=ctx,dx=0.,dy=1.,label=label))
    return rows

def aligned(row,mode):
    if mode=='raw':return features(row,{'key','shape','context','bigrams','suffix','length','status'})
    key=row['key'].casefold()
    out=[]
    for i,terms in enumerate(LEX):
        if any(re.search(r'(?<!\w)'+re.escape(w)+r'(?!\w)',key) for w in terms):
            out.append('concept:'+str(i))
    if mode=='aligned_full':
        out+=features(row,{'key','shape','context','bigrams','suffix','length','status'})
    else:
        out+=features(row,{'shape','context','length','status'})
    return sorted(set(out))

def encode(rows,vocab,mode):
    x=np.zeros((len(rows),len(vocab)),dtype=np.float32)
    for i,r in enumerate(rows):
        ids=[vocab[f] for f in aligned(r,mode) if f in vocab]
        if ids:x[i,ids]=1/len(ids)**.5
    return x,np.array([r['label'] for r in rows],dtype=np.int64)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args()
    path=Path(a.out);path.mkdir(parents=True,exist_ok=False)
    splits={s:dataset(s) for s in TEMPLATES}
    results=[]
    for mode in ('raw','aligned','aligned_full'):
        vocab={f:i for i,f in enumerate(sorted({f for r in splits['train'] for f in aligned(r,mode)}))}
        x,y=encode(splits['train'],vocab,mode)
        for hidden in (0,32,96):
            for seed in (47,73):
                w,b=train(x,y,hidden,seed,epochs=8)
                row=dict(mode=mode,hidden=hidden,seed=seed,features=len(vocab))
                for split in ('dev','test','challenge'):
                    xx,yy=encode(dataset(split) if split=='challenge' else splits[split],vocab,mode)
                    pred=predict(xx,w,b)
                    row[split]=dict(n=len(yy),correct=int((pred==yy).sum()),
                                    false_accept=int(((yy==6)&(pred!=6)).sum()))
                results.append(row)
    (path/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print('Completed',len(results))
if __name__=='__main__':main()
