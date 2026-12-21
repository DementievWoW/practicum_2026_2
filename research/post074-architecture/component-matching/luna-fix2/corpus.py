"""Frozen synthetic physical observations and independent owner registry."""
from itertools import product

RU=[('ГОРОД','Город','Талвия'),('БАНК','Банк','Веларий'),('ДОЛЖНОСТЬ','Должность','Орвент'),('СТРАНА','Гражданство','Зорения')]
EN=[('ГОРОД','City','Taloria'),('БАНК','Bank','Velmark'),('ДОЛЖНОСТЬ','Occupation','Orvellar'),('СТРАНА','Citizenship','Zorenia')]

def box(x,y,w=64,h=20): return [x,y,x+w,y+h]
def union(bs): return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]

def generate():
    physical=[]; registry=[]
    def record(words,size,tag,truths):
        idx=len(physical)
        physical.append(dict(words=words,size=size))
        for name,gold,empty in truths:
            registry.append(dict(input=idx,case=tag+name,gold=gold,empty=empty))
    for lang,n in product((RU,EN),(1,2,4,5,6,7,10,12)):
      for case in 'ABCDEF':
        words=[]; gold=[]; empty=[]
        def add(s,b):
            b=[b[0],b[1],b[0]+8*len(s),b[3]]
            words.append([s,b]); return b
        for row in range(2):
          for col in range(n):
            k,label,value=lang[(col+row)%4]
            x=120+220*col; y=40+160*row
            l=add(label,box(x,y))
            special=row==0 and col==n//2
            if special and case in 'BC':
                empty.append(l)
                if case=='C': add('Примечание' if lang is RU else 'Remark',box(x+70,y+36))
                continue
            if special and case in 'EF':
                a=add(value,box(x,y+36))
                tail='Ларвен' if lang is RU else 'Larven'
                b=add(tail,box(x,y+(62 if case=='E' else 58)))
                gold.append([k,l,a,[a]])
                continue
            v=add(value,box(x+(31 if special and case=='D' else 0),y+36))
            gold.append([k,l,v,[v]])
        size=[max(1600,220*n+300),440]
        tag=f'{0 if lang is RU else 1}.{n}.{case}'
        if case in 'EF':
            alt=[]
            for k,l,v,fr in gold:
                if l[1]==40 and l[0]==120+220*(n//2):
                    b=next(b for s,b in words if b[0]==l[0] and b[1]==40+(62 if case=='E' else 58))
                    alt.append([k,l,b,[b]] if case=='E' else [k,l,union([v,b]),[v,b]])
                else: alt.append([k,l,v,fr])
            if case=='F':
                # First reading joins the two fragments, second treats the second as a note.
                first=alt; second=gold
            else: first=gold; second=alt
            record(words,size,tag,[('a',first,empty),('b',second,empty)])
        else: record(words,size,tag,[('',gold,empty)])
    for lang,n,amb in product((RU,EN),(5,7,10,12),(False,True)):
        words=[]; labels=[]; vals=[]
        for i in range(n):
            labels.append(box(120+180*i,40,8*len(lang[0][1])))
            words.append([lang[0][1],labels[-1]])
        for i in range(n-int(amb)):
            suffix=chr((0x410 if lang is RU else 65)+i)
            value=lang[0][2]+suffix
            v=box(120+180*i+90,76,8*len(value)); vals.append(v); words.append([value,v])
        k=lang[0][0]
        if amb:
            left=[[k,labels[i],v,[v]] for i,v in enumerate(vals)]
            right=[[k,labels[i+1],v,[v]] for i,v in enumerate(vals)]
            truths=[('l',left,[labels[-1]]),('r',right,[labels[0]])]
        else:
            truths=[('',[[k,l,v,[v]] for l,v in zip(labels,vals)],[])]
        record(words,[180*n+300,180],f'chain.{0 if lang is RU else 1}.{n}.{int(amb)}',truths)
    return dict(physical=physical,registry=registry)

def observation(p):
    text=''; boxes=[]
    for s,(x,y,r,b) in sorted(p['words'],key=lambda t:(t[1][1],t[1][0],t[0])):
        if text: text+='\n'; boxes.append(None)
        text+=s
        for i in range(len(s)):
            boxes.append([x+(r-x)*i//len(s),y,x+(r-x)*(i+1)//len(s),b])
    return text,boxes
