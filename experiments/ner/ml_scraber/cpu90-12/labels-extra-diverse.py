"""Second, grouped pass over Diverse. Uses the fixed slot order read from masked templates."""
import json, hashlib, collections
from pathlib import Path
D = Path(__file__).parent
rows = (D / "diverse.jsonl").read_bytes()
assert hashlib.sha256(rows).hexdigest() == "0557e0315adb011fb98d1a7db4436acf4bb64203bfb18761b1aeb8427e174e33"
import re
r=[t for t in map(json.loads,rows.splitlines()) if t["entities"]]
f=collections.defaultdict(list)
def mask(t):
    s=t['text']
    for e in sorted(t["entities"],key=lambda x:-x['start']):
       s=s[:e["start"]]+'•'+s[e["end"]:]
    return s
for t in r: f[t["family"]].append(t)
names=sorted(f)

def display(a,b):
 for j in range(a,b): print(j,mask(f[names[j]][0]).replace('\n','↵'))
defs='f ФАМИЛИЯ i ИМЯ o ОТЧЕСТВО d ДАТА_РОЖДЕНИЯ b МЕСТО_РОЖДЕНИЯ l ЛОГИН p ПАРОЛЬ t ТОКЕН c ГОРОД s УЛИЦА h ДОМ_КВАРТИРА z ИНДЕКС k СТРАНА g МЕСТОПОЛОЖЕНИЕ a СЧЕТ n КАРТА_PAN v КАРТА_CVV y КАРТА_PIN m КАРТА_СРОК q БИК w БАНК u РАСЧЕТНЫЙ_СЧЕТ r КОРР_СЧЕТ j IBAN x SWIFT e ЭСП V VIN P ПТС A ГОСНОМЕР O ОСАГО L ВУ_СЕРИЯ N ВУ_НОМЕР S ПАСПОРТ_СЕРИЯ B ПАСПОРТ_НОМЕР I ПАСПОРТ_КЕМ_ВЫДАН D ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ C ОРГАНИЗАЦИЯ R ОТРАСЛЬ J ИНН_ЮЛ F ИНН_ФЛ G ОГРН H СНИЛС T ДОЛЖНОСТЬ Y ЗАРПЛАТА E EMAIL Z ТЕЛЕФОН U IP M MAC W URL K COOKIE Q ГЕОЛОКАЦИЯ'.split()
labels=dict(zip(defs[::2],defs[1::2]))
expected="""cshz zcsh hscz zcsh zcsh zcsh
gcshz gcshz gcshz cshzg cshzg zhscg
kgQ kgQ Qgk Qgk kgQ Qgk
zgcsh shcgz zgchs cshgz hzgcs cshgz
Wlpt Wlpt Wlpt Wlpt Wlpt tplW
lp lp pl lp pl lp
lptK lptK Ktpl lptK Klpt lptK
qwx wqx wqx wqx wqx xwq
wxqr wxqr wqxr wqxr wxqr rqxw
awqr awqr awqr awqr awqr rqwa
ynmv nmvy yvmn nmvy ynmv ynmv
nmvy mnyv yvmn nmvy ynmv mnyv
mvny mvny ynvm vynm mvyn mvny
ZEW EZW ZEW ZEW ZEW WZE
iofZE EZfio EZfoi EiofZ ZEiof EZfio
CRJG CRJG GJRC CRJG GCRJ CRJG
CJGu CJGu uGJC CJGu uCJG CJGu
CRJGu CRJGu uGJRC CRJGu uCRJG CRJGu
TYEZ TYZE ZEYT TYEZ ETYZ TYEZ
RTY TRY RTY RTY RTY YRT
TYFH TYFH TYFH TYFH TYFH HFYT
ID ID DI ID DI ID
LN LN NL LN NL LN
fioSB iofSB BSoif fioSB BfioS iofSB
SBIDNL SBIDLN SBIDLN SBIDLN SBIDLN LNDIBS
SBLN SBLN SBLN SBLN SBLN NLBS
ID ID DI ID DI ID
QUMK QUMK KMUQ QUMK KQUM QUMK
QUMW QWUM QUMW QUMW QUMW MUWQ
UMtK UMtK UMtK UMKt UMtK tKMU
ej je ej je je ej
xje xje xje xje xje ejx
aje aje aje aje aje eja
aur aur rua aru rau aru
bdk bdk kbd kbd bdk kdb
bdk kdb kdb kdb kdb kdb
FH FH FH FH FH HF
iofbd iofdb dbfoi fiodb bfiod iofdb
FH FH FH FH FH HF
PAVO AVPO OPAV VAPO OAVP PAVO
OPVA OVAP AVPO OVAP POVA OVAP
AVPO VAPO VAPO AVPO AVPO OPVA""".split()
assert len(expected)==252
def data(t):
 return [(e['type'],t['text'][e['start']:e['end']]) for e in sorted(t['entities'],key=lambda x:x['start'])]
examples=collections.defaultdict(list)
for t in r:
 for c,v in data(t):examples[c].append(v)

out = {}
for j,name in enumerate(names):
    projected = [labels[key] for key in expected[j]]
    forms = {mask(t) for t in f[name]}
    assert len({' '.join(t.split()) for t in forms}) == 1
    for t in f[name]:
        assert projected == [k for k,_ in data(t)]
        assert not re.search(r'(?<!\w)\d+|@|https?://|\{\w+\}',mask(t))
        prev = 0
        for e in sorted(t["entities"],key=lambda x:x["start"]):
            s,end=e["start"],e["end"]
            tx=t["text"]
            assert 0<=prev<=s<end<=len(tx)
            assert not s or tx[s-1] in ' \n"«'
            assert tx[end:end+1] in ' \n"»,.;'
            assert tx[s:end].strip() == tx[s:end] and '\n' not in tx[s:end]
            prev=end
    out[name]=dict(documents=len(f[name]),slots=projected,raw_layouts=len(forms),
                   masked_context_sha256=hashlib.sha256(' '.join(next(iter(forms)).split()).encode()).hexdigest())
compact = [re.sub('[^а-яa-z0-9]', '', v.casefold().replace('ё','е')) for vs in examples.values() for v in vs]
assert len(compact)==len(set(compact))==3060
city_names = {v.removeprefix('г. ') for v in examples['ГОРОД']}
issuer_names = {v.removeprefix('Отделом МВД по району ') for v in examples['ПАСПОРТ_КЕМ_ВЫДАН']}
country_points = [t['id'] for t in r if {'СТРАНА','ГЕОЛОКАЦИЯ'} <= dict(data(t)).keys()
                  and all(float(k)<0 for k in dict(data(t))['ГЕОЛОКАЦИЯ'].split(','))]
days = collections.Counter()
for v in examples['ДАТА_РОЖДЕНИЯ']:
    d=int(v.split('-')[-1] if '-' in v else re.split(r'[ ./]',v)[0])
    days[d]+=1
print(json.dumps(dict(documents=len(r),templates=len(names),slots=len(compact),distinct_compact=len(set(compact)),
                 city_issuer_reuse=len(city_names&issuer_names),birth_days=days,
                 country_docs_with_negative_lat_lon=country_points,contexts=out),
                 indent=2,ensure_ascii=False,sort_keys=True))
