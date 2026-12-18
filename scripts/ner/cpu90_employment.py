"""Employment records and monthly amounts with non-salary purposes."""
import re

from cpu90_typography import TRANSLATION

ROLE = r"(?:новая |моя |занимаемая )?должность(?: сотрудника)?|на позицию|(?:current |job )?position|job title"
SECTOR = (r"отрасль(?: деятельности)?|(?:основной )?вид деятельности(?: фирмы| компании)?|"
          r"сфера (?:деятельности|компании)|industry|business sector|sector")
# Require a delimiter, a quotation, or a copula. A bare caption can be a question.
SEP = (r"""[»"']?(?:[ \t]+(?:указан[ао]? как|указана|заполнено так|recorded on (?:the )?"""
       r"""(?:employer )?form|on file|is|was|как)\b)?"""
       r"""(?:[ \t]{0,8}[:=—-][ \t]{0,8}[«"']?|[ \t]{1,8}[«"']|"""
       r"""(?<= как) |(?<= is) |(?<= was) |(?<=указана) )""")
VALUE = r"(?P<v>[a-zа-яё][a-zа-яё -]{0,54}[a-zа-яё])"
END = r"""(?=[,.;!\n\r»"']|$)"""
PATTERNS = [(kind, re.compile(rf"\b(?:{label}){SEP}{VALUE}{END}", re.I))
            for kind, label in (("ДОЛЖНОСТЬ", ROLE), ("ОТРАСЛЬ", SECTOR))]
AFTER = re.compile(rf"""[«"']{VALUE}[»"'],? (?:это )?(?:моя |его |е[её] )?должность\b""", re.I)
PAY = re.compile(r"\b(?:зарплат\w*|заработная плата|оклад|salary|wages?)\b", re.I)
OTHER = re.compile(r"\b(?:аренд\w*|подписк\w*|обслуживани\w*|rent|rental|subscription|lease|service fee)\b", re.I)
STOP = re.compile(r"^(?:не|нет|какая|укажите|назовите|и|unknown|no|not|is|was|and|none|пример|example|available|vacant|open|filled|closed|свободна|вакантна|занята)\b", re.I)


def extend(text, predictions):
    t = text.translate(TRANSLATION)
    result = set(predictions)
    for a,b,k in predictions:
        if k == "ЗАРПЛАТА":
            left = re.split(r"[;\n.!]", t[max(0,a-94):a])[-1]
            if OTHER.search(left) and not PAY.search(left):
                result.remove((a,b,k))
    for kind, pattern in [*PATTERNS, ("ДОЛЖНОСТЬ", AFTER)]:
        for m in pattern.finditer(t):
            if STOP.match(m["v"]) or len(m["v"].split()) > 6:
                continue
            a,b = m.span("v")
            if not any(i < b and j > a for i,j,_ in result):
                result.add((a,b,kind))
    return result
