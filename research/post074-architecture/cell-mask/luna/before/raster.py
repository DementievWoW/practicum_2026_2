"""Binary scanlines, half-open rectangles and exact four-connected components."""
from collections import defaultdict

def encode(rows):
    out=[]
    for row in rows:
        if out and out[-1][1]==hex(row): out[-1][0]+=1
        else: out.append([1,hex(row)])
    return out

def decode(encoded,w,h):
    if type(w)!=int or type(h)!=int or not 0<w<=10000 or not 0<h<=10000:
        raise ValueError('size')
    rows=[]
    for count,s in encoded:
        if type(count)!=int or count<=0 or len(rows)+count>h: raise ValueError('run length')
        x=int(s,16)
        if x<0 or x.bit_length()>w: raise ValueError('pixel range')
        rows.extend([x]*count)
    if len(rows)!=h: raise ValueError('height')
    return rows

def digest(rows,w):
    import hashlib
    return hashlib.sha256(b''.join(r.to_bytes((w+7)//8,'little') for r in rows)).hexdigest()

def paint(rows,x0,y0,x1,y1):
    bits=((1<<(x1-x0))-1)<<x0
    for y in range(y0,y1): rows[y]|=bits

def runs(bits):
    while bits:
        lo=(bits & -bits).bit_length()-1
        shifted=bits>>lo
        length=(shifted ^ (shifted+1)).bit_length()-1
        yield lo,lo+length
        bits ^= ((1<<length)-1)<<lo

def components(rows,w):
    """Union overlapping free intervals on consecutive scanlines."""
    parents=[]; intervals=[]; prev=[]
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    full=(1<<w)-1; h=len(rows); operations=0
    for y,row in enumerate(rows):
        cur=[]
        for lo,hi in runs(full ^ row):
            i=len(parents); parents.append(i); intervals.append((y,lo,hi)); cur.append((lo,hi,i))
            for a,b,j in prev:
                operations+=1
                if lo<b and a<hi:
                    parents[root(i)]=root(j)
        prev=cur
    groups=defaultdict(list)
    for i,interval in enumerate(intervals): groups[root(i)].append(interval)
    result=[]
    for spans in groups.values():
        x=min(a for y,a,b in spans); r=max(b for y,a,b in spans)
        y=min(y for y,a,b in spans); bot=max(y for y,a,b in spans)+1
        area=sum(b-a for y,a,b in spans)
        edge=x==0 or r==w or y==0 or bot==h
        # exact pixels as vertical runs of identical horizontal intervals
        rects=[]; active={}
        for yy,a,b in sorted(spans):
            k=(a,b)
            if k in active and rects[active[k]][3]==yy:
                rects[active[k]][3]=yy+1
            else:
                active[k]=len(rects); rects.append([a,yy,b,yy+1])
        result.append(dict(box=[x,y,r,bot],area=area,edge=edge,
                           rectangle=area==(r-x)*(bot-y),rects=sorted(rects)))
    return sorted(result,key=lambda c:(c['box'],c['rects'])),dict(pixels=w*h,intervals=len(intervals),comparisons=operations)

def rotate_point(x,y,w,h,angle):
    if angle==0: return x,y
    if angle==90: return h-1-y,x
    if angle==180: return w-1-x,h-1-y
    if angle==270: return y,w-1-x
    raise ValueError('angle')

def transform_box(b,w,h,angle,dx=0,dy=0):
    x,y,r,t=b
    pts=[rotate_point(a,c,w,h,angle) for a in (x,r-1) for c in (y,t-1)]
    return [min(p[0] for p in pts)+dx,min(p[1] for p in pts)+dy,
            max(p[0] for p in pts)+dx+1,max(p[1] for p in pts)+dy+1]

def transform_rows(rows,w,angle,dx=0,dy=0):
    h=len(rows); ww,hh=(h,w) if angle%180 else (w,h)
    out=[0]*(hh+dy)
    for y,row in enumerate(rows):
        for a,b in runs(row):
            if angle in (0,180):
                yy=y if angle==0 else h-1-y
                lo,hi=(a,b) if angle==0 else (w-b,w-a)
                out[yy+dy]|=((1<<(hi-lo))-1)<<(lo+dx)
            else:
                for x in range(a,b):
                    xx,yy=rotate_point(x,y,w,h,angle)
                    out[yy+dy]|=1<<(xx+dx)
    return out,ww+dx
