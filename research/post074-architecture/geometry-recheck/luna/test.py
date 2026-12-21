"""Addressed physical controls; no candidate calls."""
import json,sys,copy
from collections import Counter
from pathlib import Path
from run import build,validate,rot,inverse,union
p=json.loads(Path(sys.argv[1]).read_text())
def words(q):
    return Counter((s,tuple(inverse(b,q['size'],q['angle']))) for s,b in q['physical'])
def reject(q):
    try: validate(q)
    except AssertionError: return
    raise AssertionError('invalid geometry accepted')
sing=p['singles']
assert len(sing)==50
assert len({str(sorted(s['probe']['physical'])) for s in sing})==50
for s in sing:
    q=s['probe']; validate(q); validate(s['clean'])
    f=s['factor']; lv=q['level']; a=words(q); c=words(s['clean'])
    if f!='rotation': assert a!=c
    if f=='missing': assert len(q['empty'])==(1 if lv<5 else 3)
    if f=='shift':
        removed=c-a; added=a-c
        assert sum(removed.values())==sum(added.values())==1
        (_,old),=removed; (_,new),=added
        assert new==(old[0]+lv,old[1],old[2]+lv,old[3])
    if f=='wrap':
        tails=[b for t,b in a-c if t=='Вела']
        assert len(tails)==(1 if lv<5 else 2)
        if lv==5: assert len({b[1] for b in tails})==2
    if f=='duplicate':
        assert sum((a-c).values())==(1 if lv<5 else 2)
        assert not c-a
    if f=='noise':
        added=[b for t,b in a-c if t=='Шум']
        assert len(added)==(1 if lv<5 else 2)
        if lv==5: assert len({b[1] for b in added})==2
    if f=='sections': assert len(q['gold'])==3*(lv+1)
    if f=='columns': assert len(q['gold'])==2*lv
    if f=='rotation': assert q['angle']==[90,180,270,90,270][s['index']]
    if f=='overlap':
        note,=[b for t,b in a if t=='Заметка']
        v=q['gold'][0][2]
        assert (min(note[2],v[2])-max(note[0],v[0]))*20==lv*20
        bad=copy.deepcopy(q)
        for word in bad['physical']:
            if word[0]=='Заметка': word[1]=[v[2],v[1],v[2]+64,v[3]]
        reject(bad)
    if f=='swap':
        assert Counter(map(str,q['gold']))!=Counter(map(str,s['clean']['gold']))
    bad=copy.deepcopy(q);bad['gold'][0][0]='НЕВЕРНЫЙ_ТИП';reject(bad)
    if f=='wrap' and lv==1:
        bad=copy.deepcopy(q);bad['gold'][0][2][2]-=1;reject(bad)
    bad=copy.deepcopy(q);bad['physical'][0][1][2]=bad['physical'][0][1][0];reject(bad)
for pair in p['pairs']:
    c,a,b,ab=pair['states']
    for q in (c,a,b,ab): validate(q)
    C,A,B,AB=map(words,(c,a,b,ab))
    # Rotation is removed here; its physical presence is checked separately.
    f,g=pair['factors']
    if f!='rotation' and g!='rotation':
        assert A-C==AB-B and C-A==B-AB, pair['factors']
        assert B-C==AB-A and C-B==A-AB, pair['factors']
    if 'rotation' in (f,g):
        assert ab['angle']==90
        other=b if f=='rotation' else a
        assert words(ab)==words(other)
        assert words(a if f=='rotation' else b)==C
    else: assert A!=C and B!=C
# 0/360 same physical input, opposite rotation distinct
assert words(build(['rotation'],90))==words(build(['rotation'],270))
assert build(['rotation'],90)['physical']!=build(['rotation'],270)['physical']
assert rot((120,40,184,60),(1600,440),0)==rot((120,40,184,60),(1600,440),360)
print('50 probes, 15 factorial contrasts, geometry and rotation controls passed')
