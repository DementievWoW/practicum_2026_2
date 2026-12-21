"""Frozen synthetic observations. Ownership is a separate registry."""
from itertools import product
from raster import encode,paint,digest

RU=[('ГОРОД','Город','Талвия'),('БАНК','Банк','Веларий'),('ДОЛЖНОСТЬ','Должность','Орвент'),('СТРАНА','Гражданство','Зорения')]
EN=[('ГОРОД','City','Taloria'),('БАНК','Bank','Velmark'),('ДОЛЖНОСТЬ','Occupation','Orvellar'),('СТРАНА','Citizenship','Zorenia')]

def union(bs):
    return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]

def generate():
    physical=[]; registry=[]
    for li,n,case in product(range(2),(1,5,7),'ABCDEFGH'):
        lang=(RU,EN)[li]; w=40+180*n; h=144; target=n//2
        words=[]; rows=[0]*h; gold=[]; empty=[]
        def word(s,x,y):
            b=[x,y,x+6*len(s),y+16]
            assert 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h
            words.append([s,b]); return b
        for i in range(n):
            x=20+180*i; y=16; r=x+160; bot=128
            if i!=target or case!='G':
                for rect in ((x,y,r,y+1),(x,bot-1,r,bot),(x,y,x+1,bot),(r-1,y,r,bot)):
                    paint(rows,*rect)
            if i==target and case in 'ADEF':
                yy=52 if case in 'AE' else 90
                paint(rows,x+1,yy,r-1,yy+1)
                if case in 'EF': rows[yy] &= ~(1<<(x+80))
            k,label,value=lang[i%4]
            if i!=target:
                l=word(label,x+12,26); v=word(value,x+12,64)
                gold.append([k,l,v,[v]])
            elif case=='H':
                k2,label2,_=lang[1]
                k,label,value=lang[0]
                l=word(label,x+12,24); l2=word(label2,x+12,44)
                v=word(value,x+12,76)
                alt=([k,l,v,[v]],[k2,l2,v,[v]])
            else:
                l=word(label,x+12,26)
                a=word(value,x+12,64)
                if case in 'CDF':
                    b=word('Ларвен' if li==0 else 'Larven',x+12,96)
                if case=='A': empty.append(l)
                elif case=='C': gold.append([k,l,union([a,b]),[a,b]])
                elif case in 'DF': gold.append([k,l,a,[a]])
                else: gold.append([k,l,a,[a]])
        p=dict(size=[w,h],words=words,mask=encode(rows),pixel_sha256=digest(rows,w))
        idx=len(physical); physical.append(p)
        tag=f'{li}.{n}.{case}'
        def reg(s,g,e):
            registry.append(dict(input=idx,case=tag+s,gold=g,empty=e))
        if case=='H':
            ordinary=[g for g in gold]
            reg('a',ordinary+[alt[0]],[alt[1][1]])
            reg('b',ordinary+[alt[1]],[alt[0][1]])
        elif case in 'BEG':
            l=next(g[1] for g in gold if g[1][0]==20+180*target+12 and g[1][1]==26)
            reg('a',[g for g in gold if g[1]!=l],[l]); reg('b',gold,[])
        elif case=='F':
            reg('a',gold,[])
            alt=[([k,l,union([a,b]),[a,b]] if l[0]==20+180*target+12 else [k,l,v,fr])
                 for k,l,v,fr in gold]
            reg('b',alt,[])
        else: reg('',gold,empty)
    return dict(physical=physical,registry=registry)
