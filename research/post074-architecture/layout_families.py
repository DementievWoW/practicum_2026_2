"""Held-out synthetic layouts. Rotation is supplied as an oracle, not inferred."""
from collections import defaultdict
from pathlib import Path
import json,sys
from forms import Page, RU, EN, union
from methods import lines,columns,propose
from metrics import connections,count,reference_rotate
from source import restore

CASES=('clean','shift','stagger','empty','refusal','same','wrap','decoy','orphan')

def generate(family,case,angle):
    p=Page(f'{family}-{case}-{angle}',case,(1200,900),[],[],[],[])
    roles=(RU if case in ('clean','empty','same','decoy') else EN)
    h=20
    def put(s,x,y):
        box=(x,y,x+8*len(s),y+h)
        assert 0<=x<box[2]<=1200 and 0<=y<box[3]<=900
        p.words.append((s,box))
        return box
    for col in range(2):
        for row in range(3):
            idx=col*3+row
            k,label,value=roles[idx%4]
            x=40+col*580
            y=50+row*260+col*12
            inline=family=='inline' or (family=='mixed' and row%2==1)
            lb=put(label,x,y)
            if case=='empty' and idx%2==0:
                p.empty.append(lb)
                continue
            if inline:
                vx,vy=x+260,y
            else:
                vx,vy=x,y+55
            if case=='shift':
                vx+=55 if not inline else 30
            if case=='stagger':
                vy+=12 if inline else 35
            if case=='refusal' and idx%2==0:
                put('none',vx,vy)
                p.empty.append(lb)
                continue
            if case=='same':
                value='Лумир'
            if case=='decoy':
                put('Макет',vx+150,vy)
            if case in ('wrap','orphan'):
                parts=[put(value,vx,vy)]
                tail=put('Vela',vx,vy+30)
                if case=='wrap':parts.append(tail)
            else:
                parts=[put(value,vx,vy)]
            p.gold.append((str(idx),k,lb,union(parts),parts))
    return p

def turn(box,angle,w,h):
    if box is None: return None
    x,y,r,b=box
    if angle==0:return box
    if angle==90:return y,w-r,b,w-x
    if angle==180:return w-r,h-b,w-x,h-y
    if angle==270:return h-b,x,h-y,r
    raise ValueError(angle)

def normalized(p,angle):
    text,boxes=p.observation()
    w,h=p.size
    rotated=[turn(b,angle,w,h) for b in boxes]
    restored=[restore(b,angle,w,h) for b in rotated]
    assert restored==boxes
    return text,restored

def local(text,boxes):
    h,rows=lines(text,boxes)
    if not h:return []
    cells=[c for row in rows for c in row]
    labels=[(columns.field(c.text),c) for c in cells if columns.field(c.text)]
    values=[c for c in cells if not columns.field(c.text)]
    candidates=[]
    for k,a in labels:
        for b in values:
            if not columns.valid(k,b.text):continue
            dx=(b.box[0]-a.box[0])/h
            dy=(b.box[1]-a.box[1])/h
            if abs(dx)<=3.5 and 1.1<=dy<=5:
                cost=abs(dx)+abs(dy-2.75)
            elif 0<dx<=15 and abs(dy)<=.6:
                cost=abs(dy)+abs(dx-13)/4
            else:continue
            candidates.append((cost,k,a.box,b.box))
    used_l,used_v=set(),set()
    out=[]
    for cost,k,l,v in sorted(candidates):
        if l in used_l or v in used_v:continue
        rival=[c for c,kk,ll,vv in candidates
               if (ll==l or vv==v) and (ll,vv)!=(l,v)]
        if rival and min(rival)-cost<.25:continue
        out.append((k,l,v));used_l.add(l);used_v.add(v)
    return out

def joined(text,boxes):
    h,rows=lines(text,boxes)
    if not h:return []
    cells=[c for row in rows for c in row]
    labels=[(columns.field(c.text),c) for c in cells if columns.field(c.text)]
    values=[c for c in cells if not columns.field(c.text)]
    candidates=[]
    for b in values:
        following=[c for c in values if abs(c.box[0]-b.box[0])<=h/2
                   and 1.1*h<=c.box[1]-b.box[1]<=1.8*h]
        if len(following)!=1:continue
        c=following[0]
        if any(abs(a.box[1]-c.box[1])<=h/2 and abs(a.box[0]-c.box[0])<=15*h
               for k,a in labels):continue
        from methods import combine as join_cells
        merged=join_cells([b,c])
        if any(columns.valid(k,merged.text) and columns.valid(k,b.text)
               and -h/2<=b.box[1]-a.box[1]<=5*h and abs(b.box[0]-a.box[0])<=15*h
               for k,a in labels):
            candidates.append((b,c,merged))
    consumed=set()
    merged=[]
    for b,c,v in candidates:
        if b not in consumed and c not in consumed:
            consumed.update((b,c));merged.append(v)
    values=[v for v in values if v not in consumed]+merged
    options=[]
    for k,a in labels:
        for b in values:
            if not columns.valid(k,b.text):continue
            dx=(b.box[0]-a.box[0])/h
            dy=(b.box[1]-a.box[1])/h
            if abs(dx)<=3.5 and 1.1<=dy<=5:
                cost=abs(dx)+abs(dy-2.75)
            elif 0<dx<=15 and abs(dy)<=.6:
                cost=abs(dy)+abs(dx-13)/4
            else:continue
            options.append((cost,k,a.box,b.box))
    used_l,used_v=set(),set()
    out=[]
    for cost,k,l,v in sorted(options):
        if l in used_l or v in used_v:continue
        rival=[c for c,kk,ll,vv in options if (ll==l or vv==v) and (ll,vv)!=(l,v)]
        if rival and min(rival)-cost<.25:continue
        out.append((k,l,v));used_l.add(l);used_v.add(v)
    return out

def run():
    report={}
    for family in ('stacked','inline','mixed'):
        for case in CASES:
            for angle in (0,90,180,270):
                p=generate(family,case,angle)
                text,boxes=normalized(p,angle)
                # Independent pixel-corner reference for every observed box.
                for box in boxes:
                    if box is not None:
                        assert turn(box,angle,*p.size)==reference_rotate(box,p.size,(360-angle)%360)
                bucket=report.setdefault(family,{}).setdefault(case,{})
                for name,pairs in [('46a',propose('46a',text,boxes)[0]),
                                   ('local',local(text,boxes)),('joined',joined(text,boxes))]:
                    tp,fp,fn=connections(p,pairs)
                    stat=bucket.setdefault(name,dict(tp=0,fp=0,fn=0,new_fp=0))
                    base=propose('46a',text,boxes)[0]
                    _,base_fp,_=connections(p,base)
                    for key,v in [('tp',tp),('fp',fp),('fn',fn),('new_fp',fp-base_fp)]:
                        stat[key]+=count(v)
    return report

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),ensure_ascii=False,indent=2)+'\n')
