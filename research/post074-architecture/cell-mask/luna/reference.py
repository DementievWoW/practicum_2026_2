"""Independent specification oracle for scanline masks and expected ownership."""
from collections import Counter

def ref_rows(n,case):
    w=40+180*n
    rows=[0]*144
    for y in range(144):
      for x in range(w):
        col=(x-20)//180
        if not 0<=col<n: continue
        xx=x-20-180*col
        if not 0<=xx<160: continue
        target=col==n//2
        if target and case=='G': continue
        border=16<=y<128 and (xx in (0,159) or y in (16,127))
        divider=target and 1<=xx<159 and (
            (case in 'AE' and y==52) or (case in 'DF' and y==90))
        if target and case in 'EF' and xx==80: divider=False
        if border or divider: rows[y] |= 1<<x
    return rows

def expected_rooms(n,case):
    # Independent analytical free interior topology. A gap in a divider
    # connects the two sides into a single nonrectangular component.
    w=40+180*n; h=144
    rooms=[]
    for i in range(n):
        if i==n//2 and case=='G': continue
        x=21+180*i; r=x+158
        split=52 if case in 'AE' else 90
        target=i==n//2
        if target and case in 'AD':
            rs=[[[x,17,r,split]],[[x,split+1,r,127]]]
        elif target and case in 'EF':
            rs=[[[x,17,r,split],[x,split+1,r,127],[x+79,split,x+80,split+1]]]
            # canonicalize by accumulating exact row bits
        else: rs=[[[x,17,r,127]]]
        for rects in rs:
            rows=[0]*h
            for a,b,c,d in rects:
                for yy in range(b,d): rows[yy]|=((1<<(c-a))-1)<<a
            rooms.append(rows)
    return rooms

def pixels_of_room(room,h):
    rows=[0]*h
    for x,y,r,b in room['rects']:
        for yy in range(y,b):
            bits=((1<<(r-x))-1)<<x
            assert not rows[yy]&bits
            rows[yy]|=bits
    return rows

def verify(n,case,rows,rooms):
    assert rows==ref_rows(n,case)
    h=len(rows); w=40+180*n
    expected=expected_rooms(n,case)
    def sig(rs): return tuple(rs)
    got=[pixels_of_room(c,h) for c in rooms if not c['edge']]
    assert Counter(map(sig,got))==Counter(map(sig,expected))
    occupied=[0]*h
    for c in rooms:
        px=pixels_of_room(c,h)
        assert sum(r.bit_count() for r in px)==c['area']
        for y,r in enumerate(px):
            assert not (r & (rows[y]|occupied[y]))
            occupied[y]|=r
    assert all((occupied[y]|rows[y])==(1<<w)-1 for y in range(h))

def small_bfs(rows,w):
    """Independent pixel-set four-neighbor traversal for boundary probes."""
    unseen={(x,y) for y,row in enumerate(rows) for x in range(w) if not(row>>x)&1}
    out=[]
    while unseen:
        start=unseen.pop(); todo=[start]; comp={start}
        while todo:
            x,y=todo.pop()
            for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if p in unseen: unseen.remove(p); comp.add(p); todo.append(p)
        out.append(frozenset(comp))
    return set(out)
