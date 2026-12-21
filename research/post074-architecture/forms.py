"""Generator and separate registry. No imports from the candidate or scorer."""
from itertools import permutations, product
from dataclasses import dataclass

RU = [
    ('ГОРОД','Город','Лумир'), ('БАНК','Банк','Зетфонд'),
    ('ДОЛЖНОСТЬ','Должность','Снежник'), ('СТРАНА','Гражданство','Мелия'),
]
EN = [
    ('СТРАНА','Citizenship','Ardovia'), ('ДОЛЖНОСТЬ','Occupation','Mistseer'),
    ('ГОРОД','City','Orbella'), ('БАНК','Bank','Faycredit'),
]
CASES = ('clean','hole','single','all_empty','noise','missing_label','refusal','same',
         'shift','stagger','wrap','offset','offset_hole','drift','swap','typed_cross',
         'partial','blocked','extra','off_axis','fragment','repeat_header')

@dataclass
class Page:
    id: str
    case: str
    size: tuple
    words: list
    gold: list
    empty: list
    prior: list
    def observation(self):
        text, boxes = '', []
        # Explicit character positions. Owner IDs never enter inference.
        for s,(x,y,r,b) in sorted(self.words,key=lambda t:(t[1][1],t[1][0],t[0])):
            if text:
                text+='\n'
                boxes.append(None)
            text+=s
            for i,ch in enumerate(s):
                boxes.append((x+(r-x)*i//len(s), y, x+(r-x)*(i+1)//len(s), b) if ch!=' ' else None)
        assert len(text)==len(boxes)
        return text,boxes

def union(boxes):
    return (min(b[0] for b in boxes),min(b[1] for b in boxes),
            max(b[2] for b in boxes),max(b[3] for b in boxes))

def make(split, number, case, n, rows, h, stride, roles, mask=None, delta=0, owner=None):
    pitch = stride*h
    w = 20*h+(n-1)*pitch
    page=Page(f'{split}-{number:04}-{case}', case, (w,(rows*10+3)*h),[],[],[],[])
    # An owner is a physical section/column. All references precede algorithm calls.
    def place(s,x,y,cut=0):
        box=(x,y+cut,x+len(s)*(h*2//5),y+h)
        assert 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=page.size[1]
        page.words.append((s,box))
        return box
    target=number%n
    sign=1 if (number//n)%2==0 else -1
    for i in range(rows):
        top=(2+i*10)*h
        for j,(k,key,value) in enumerate(roles):
            first=i==0
            focus=first and j==target
            x=8*h+j*pitch
            y=top+2*h
            if case=='typed_cross' and j<2:
                k,key,value=[('ИНДЕКС','Postcode','000000'),('ФАМИЛИЯ','Surname','Vemora')][j]
            if case=='swap' and j<2:
                k,key,value=roles[1-j]
            if case=='missing_label' and focus:
                place(value,x,y)
                continue
            if case=='repeat_header' and first:
                page.empty.append(place(key,x,top))
                top_label=top+2*h
                y+=2*h
            else:
                top_label=top
            label=place(key,x,top_label)
            if (case in ('hole','offset_hole','noise') and focus or
                case=='single' and j!=target or case=='all_empty' or
                case=='sweep' and not (mask & 1<<j) or
                case=='twin' and first and j<2 and owner!=j or
                case=='refusal' and focus):
                page.empty.append(label)
                if case=='noise':
                    place('Draft' if split=='check' else 'Макет', x,y)
                if case=='refusal':
                    place('none' if split=='check' else 'нет', x,y)
                continue
            if case=='same': value='Верна' if split=='dev' else 'Rovia'
            if case=='shift' and focus: x+=sign*(3*h//2+1)
            if case=='stagger' and focus: y+=h
            if case=='offset' or case=='offset_hole': x+=sign*(pitch//2+1)
            if case=='drift': x+=sign*(pitch//2 + (h if first else -h))
            if case=='off_axis' and focus: x+=sign*4*h
            if case=='typed_cross' and first and j<2:
                x+=(1-2*j)*(pitch//2+1)
                y+=j*(h+1)
            if case=='sweep': x+=delta
            if case=='twin' and first and j<2: x=8*h+pitch//2
            if case=='extra' and focus:
                place('Draft',x+9*h//2,y)
            if case=='wrap' and focus:
                fragments=[place(value,x,y),place('Vela',x,y+3*h//2)]
            elif case=='fragment' and focus:
                fragments=[place(value,x,y),place('Zeta',x+len(value)*(h*2//5)+h//2,y)]
            else:
                fragments=[place(value,x,y,h//2 if focus and case=='partial' else 0)]
            vb=union(fragments)
            page.gold.append((f'{i}.{j}',k,label,vb,fragments))
            if case=='blocked' and focus:
                page.prior.append(('УЛИЦА',(vb[2]-h,y,vb[2]+h,y+h)))
    # Coincident words are not observable as separate input objects.
    assert len({b for _,b in page.words})==len(page.words)
    return page

def regular(split):
    for num,(n,rows,p) in enumerate(product((2,3,4), (1,2) if split=='dev' else (1,3),range(4))):
        roles=(RU if split=='dev' else EN)
        h=20 if split=='dev' else (16,18,22,24)[p]
        stride=10 if split=='dev' else (9,11,12,10)[p]
        for case in CASES:
            yield make(split,num,case,n,rows,h,stride,(roles[p:]+roles[:p])[:n])

def stress():
    # 6 orders x 8 missingness masks x 9 common offsets. Empty inputs deduplicated.
    seen=set()
    num=0
    for order,mask,delta in product(permutations(RU[:3]),range(8),(-101,-100,-99,-31,0,31,99,100,101)):
        page=make('stress',num,'sweep',3,1,20,10,order,mask,delta)
        obs=tuple(sorted(page.words))
        if obs not in seen:
            seen.add(obs)
            yield page
            num+=1
    for j,order in enumerate(permutations(RU[:3])):
        for owner in (0,1):
            # Two different latent assignments, identical observable content.
            row=[(k,label,'Лумир') for k,label,_ in order]
            yield make('stress',num,'twin',3,2,20,10,row,owner=owner)
            num+=1
