"""Exact integer assignment with optional unmatched vertices."""
from collections import defaultdict

def components(w, m):
    n=len(w)
    adj=[[] for _ in range(n+m)]
    for i,row in enumerate(w):
        for j,v in enumerate(row):
            if v>0:
                adj[i].append(n+j); adj[n+j].append(i)
    seen=set(); result=[]
    for start in range(n+m):
        if start in seen: continue
        stack=[start]; seen.add(start); vertices=[]
        while stack:
            a=stack.pop(); vertices.append(a)
            for b in adj[a]:
                if b not in seen: seen.add(b); stack.append(b)
        result.append((sorted(i for i in vertices if i<n),
                       sorted(i-n for i in vertices if i>=n)))
    return result

def optimum(w, m, ban=None):
    """Hungarian shortest augmenting paths; n dummy columns allow abstention."""
    n=len(w)
    if not n: return 0,(),0
    assert all(len(r)==m for r in w)
    q=m+n
    u=[0]*(n+1); v=[0]*(q+1); p=[0]*(q+1); way=[0]*(q+1)
    scans=0
    for i in range(1,n+1):
        p[0]=i; j0=0; dist=[float('inf')]*(q+1); used=[False]*(q+1)
        while True:
            used[j0]=True; i0=p[j0]; delta=float('inf'); j1=0
            for j in range(1,q+1):
                if used[j]: continue
                scans+=1
                val=w[i0-1][j-1] if j<=m and (i0-1,j-1)!=ban else 0
                cur=-max(0,val)-u[i0]-v[j]
                if cur<dist[j]: dist[j]=cur; way[j]=j0
                if dist[j]<delta: delta=dist[j]; j1=j
            for j in range(q+1):
                if used[j]: u[p[j]]+=delta; v[j]-=delta
                else: dist[j]-=delta
            j0=j1
            if p[j0]==0: break
        while True:
            j1=way[j0]; p[j0]=p[j1]; j0=j1
            if j0==0: break
    edges=tuple(sorted((p[j]-1,j-1) for j in range(1,m+1)
                       if p[j] and w[p[j]-1][j-1]>0 and (p[j]-1,j-1)!=ban))
    value=sum(w[i][j] for i,j in edges)
    # Primal/dual certificate for the rectangular minimum-cost assignment.
    assert -value==sum(u[1:])+sum(v[1:])
    for i in range(1,n+1):
        for j in range(1,q+1):
            cost=-max(0,w[i-1][j-1] if j<=m and (i-1,j-1)!=ban else 0)
            assert u[i]+v[j]<=cost
    return value,edges,scans

def mandatory(w,m):
    total,chosen,scans=optimum(w,m)
    forced=[]; checks=[]
    for e in chosen:
        alt,path,cost=optimum(w,m,e); scans+=cost
        checks.append((e,alt,path))
        if alt<total: forced.append(e)
    return total,tuple(forced),dict(chosen=chosen,removals=checks,scans=scans)

def decomposed(w,m):
    total=0; forced=[]; trace=[]
    for ls,rs in components(w,m):
        sub=[[w[i][j] for j in rs] for i in ls]
        val,edges,t=mandatory(sub,len(rs))
        mapped=[(ls[i],rs[j]) for i,j in edges]
        total+=val; forced.extend(mapped)
        trace.append(dict(left=ls,right=rs,weight=val,forced=mapped,detail=t))
    return total,tuple(sorted(forced)),trace

def brute(w,m):
    """Independent enumeration, including every partial matching."""
    best=-1; common=None
    def visit(i,used,score,edges):
        nonlocal best,common
        if i==len(w):
            if score>best: best=score; common=set(edges)
            elif score==best: common.intersection_update(edges)
            return
        visit(i+1,used,score,edges)
        for j in range(m):
            if j not in used and w[i][j]>0:
                visit(i+1,used|{j},score+w[i][j],edges+[(i,j)])
    visit(0,set(),0,[])
    return best,tuple(sorted(common))
