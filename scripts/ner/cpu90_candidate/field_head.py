"""Small CPU classifier for pairs missed by the existing text detector."""
from pathlib import Path
import re
import hashlib
import numpy as np
from cpu90_candidate import anchor

META = re.compile(
    r"\b(?:цвет\w*|шрифт\w*|видимост\w*|ширин\w*|высот\w*|подсказк\w*|стил[ьяеи]|"
    r"показывать|отображать|скрывать|отображени[ея]|заголовок|описание|колонк[аи]|"
    r"color|colour|font|visible|visibility|tooltip|width|height|title|caption|"
    r"description|style|display|readonly|enabled|placeholder|validation|metadata|label)\b"
)
# Match complete refusal values. Prefixes such as "No Name Bank" are names.
# Match complete status phrases. A name with additional words is not a status.
RU_PARTICIPLE = (
    r"(?:указан|сообщен|предоставлен|раскрыт|заполнен|определен|"
    r"установлен|задан|назван|записан|внесен|найден)(?:а|о|ы)?"
)
RU_STATUS = (
    rf"не (?:{RU_PARTICIPLE}|сообщается|указывается|предоставляется|"
    r"раскрывается|разглашается|определяется|установлен|доступ(?:ен|на|но|ны))"
)
RU_ABSENCE = r"нет(?: (?:данных|ответа|информации|сведений|значения)(?: (?:о|об|по) [\w-]+(?: [\w-]+){0,3})?)?"
EN_STATUS = (
    r"(?:not (?:yet )?(?:provided|specified|available|known|given|disclosed|"
    r"supplied|shared|applicable|entered|set|recorded|defined)|"
    r"no(?: (?:data|answer|information|name|comment|value)(?: (?:provided|available|given))?)?)"
)
REFUSAL = re.compile(
    rf"^(?:{RU_ABSENCE}|{RU_STATUS}|{EN_STATUS}|неизвест(?:но|ен|на|ны)|никак|"
    r"отказ(?: от ответа)?|пусто|удалено|скрыто|отсутствует|"
    r"не (?:(?:буду|могу|хочу) )?(?:сообщаю|сообщать|указываю|указывать|"
    r"называю|называть|помню|знаю|скажу|сказать|сообщу|укажу|предоставлю|"
    r"предоставляю|предоставлять|отвечать|раскрываю|раскрывать|дам)(?: .+)?|"
    r"отказываюсь(?: .+)?|"
    r"(?:пароль|логин|токен|банк|значение|ответ) (?:отсутствует|не указан|не указано)|"
    r"без (?:ответа|данных)|none|null|unknown|redacted|skipped|unset|masked|"
    r"declined|n/a)[.!?]?$"
)

BANK_KEY = re.compile(r"\b(?:банк\w*|bank|credit institution)\b")


def refuses(key, value):
    """Recognize whole refusal phrases in the context of a field."""
    k, v = anchor.normalize(key), anchor.normalize(value)
    if (anchor.field(k) == "БАНК" or BANK_KEY.search(k)) and v.rstrip(".!?") == "no name":
        return False
    return bool(REFUSAL.fullmatch(v))



def features(key, value):
    """Key subwords, coarse value shape, and explicit abstention evidence."""
    k = anchor.normalize(key)
    v = anchor.normalize(value)
    out = set()
    for word in re.findall(r"[^\W\d_]+", k):
        out.add("w:" + word)
        s = "^" + word + "$"
        for n in (3, 4):
            out.update("k:" + s[i:i+n] for i in range(len(s)-n+1))
    digits = sum(c.isdigit() for c in value)
    letters = sum(c.isalpha() for c in value)
    shape = re.sub(r"[a-zA-Z]+", "L", value)
    shape = re.sub("[а-яА-ЯёЁ]+", "R", shape)
    shape = re.sub(r"\d+", "D", shape)
    out.update(("s:" + shape[:32], "digits:" + str(min(24, digits)),
                "letters:" + str(min(10, letters//3)), "words:" + str(min(6, len(v.split())))))
    if value[:1].isupper():
        out.add("capital")
    if META.search(k) or anchor.FORBID.search(k):
        out.add("metadata")
    if refuses(k, v):
        out.add("refusal")
    return sorted(out)


class Head:
    def __init__(self, path, digest=None):
        path = Path(path)
        if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Field classifier checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.index = {word: i for i, word in enumerate(data["features"].tolist())}
            self.labels = data["labels"].tolist()
            self.embedding = data["embedding"]
            self.bias = data["bias"]
            self.output = data["output"] if "output" in data else None
        if set(self.labels) != set(anchor.aliases.values()) | {"NONE"}:
            raise ValueError("Unexpected field classes")

    def classify(self, key, value):
        indices = [self.index[f] for f in features(key, value) if f in self.index]
        if not indices:
            return "NONE", 1.0
        z = self.embedding[indices].sum(axis=0) / np.float32(len(indices)**0.5)
        if self.output is not None:
            z = np.maximum(0, z) @ self.output
        z = z + self.bias
        idx = int(z.argmax())
        return self.labels[idx], float(1.0 / np.exp(z-z[idx]).sum())

# These candidates only supply well-delimited slots. Offsets always refer to the
# original unnormalized text, including quoted strings and CRLF separators.
EXTRA = (
    re.compile(r'(?im)^[ \t]*(?:[-•][ \t]+)?(?P<key>[\w .()/№-]{2,68})[ \t]*(?:=|:|→|=>|\t|—)[ \t]*(?P<value>[^\r\n\t;|]{1,140})\r?$'),
    re.compile(r'(?im)^(?:under|for|напротив поля|в поле|в графе)\s+[«“"]?(?P<key>[^«»“”"\r\n]{2,68}?)[»”"]?\s+(?:we have|записано|указано|стоит|значится)\s+(?P<value>[^\r\n]{1,140}?)[.]?\r?$'),
    re.compile(r'(?im)(?:^|[.] +)(?P<value>[^\r\n()]{1,140}?) +\((?:графа |поле )?[«“"]?(?P<key>[^()«»“”"\r\n]{2,68})[»”"]?\)(?=[.]|$)'),
    re.compile(r'(?im)(?:^|[.] +)(?P<key>[\w .()/№-]{2,68}?) +(?:reads|contains|is) +[“«"](?P<value>[^”»"\r\n]{1,140})[”»"]'),
    re.compile(r'(?im)^[ \t]*(?P<key>[^?\r\n]{2,68})\?[ \t]*\r?\n(?:[-—] *|(?:ответ|reply|answer|заявитель|клиент) *[:—] *)(?P<value>[^\r\n]{1,140})\r?$'),
)


def pairs(text, extended):
    yield from anchor.pairs(text)
    if not extended:
        return
    fmt, cells = anchor.parse(text)
    if fmt in ("invalid", "json"):
        if fmt == "json":
            yield from cells
        return
    if fmt in ("xml", "brackets", "tsv", "csv,", "csv;"):
        yield from cells
    for rx in EXTRA:
        for m in rx.finditer(text):
            yield m["key"], *m.span("value")


def proposals(model, text, base, extended=True):
    seen = set()
    for key, a, b in pairs(text, extended):
        a += len(text[a:b]) - len(text[a:b].lstrip())
        b = a + len(text[a:b].rstrip())
        if b-a > 1 and (text[a], text[b-1]) in [('«','»'),('“','”'),('"','"'),("'","'")]:
            a, b = a+1, b-1
        if a >= b or any(a < y and b > x for x,y,_ in base):
            continue
        key = anchor.normalize(key).strip('«»" ')
        if not 2 <= len(key) <= 68 or (a,b,key) in seen:
            continue
        seen.add((a,b,key))
        value = text[a:b]
        if META.search(key) or anchor.FORBID.search(key) or refuses(key, value):
            continue
        if any(c in value for c in ("\t","\n",";"," → "," | ",": ")) or anchor.field(value):
            continue
        label, probability = model.classify(key, value)
        if label == "NONE" or not anchor.valid(label, value):
            continue
        known = anchor.field(key)
        if known and known != label:
            continue
        if label in ("ПАРОЛЬ", "ТОКЕН", "ЛОГИН", "COOKIE") and (
                value.isdigit() or value.casefold() in {"true","false","root","error","success","anonymous","default","system"}):
            continue
        if label in ("ПАРОЛЬ", "ТОКЕН") and not (any(c.isdigit() for c in value) and any(c.isalpha() for c in value)):
            continue
        yield a,b,label,probability


def merge(existing, candidates, threshold):
    found = set(existing)
    for a,b,k,p in sorted(candidates, key=lambda x:(-x[3],x[0],-x[1],x[2])):
        if p >= threshold and not any(a < y and b > x for x,y,_ in found):
            found.add((a,b,k))
    return found
